require 'io/wait'
require 'json'
require 'webrick'
require_relative '../dashboard'
require_relative '../errors'

module Citron
  class Server
    # Largest request body read, images included.
    MAX_BODY = 64*1024**2
    class TooLarge < StandardError; end

    # A queued client that closed its connection makes the socket readable at
    # EOF. Peeking leaves any pipelined request bytes for WEBrick.
    def self.disconnected?(socket)
      return false unless socket && !socket.closed?
      return false unless socket.wait_readable(0)
      socket.recv_nonblock(1, Socket::MSG_PEEK, exception: false).then { |data| data == '' || data.nil? }
    rescue IOError, SystemCallError
      true
    end

    # The listener: routes, request bodies and how failures are answered.
    module Http
      # ui: the directory of the chat UI, or nil to serve without one.
      def http(host, port, ui)
        server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
          DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
            'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
        %w[/v1 /props /slots /health /tools /metrics /stats /dashboard].each do |prefix|
          server.mount_proc(prefix) { |req,res| handle(req,res) }
        end
        server.mount_proc('/') { |req,res| handle(req,res) } unless ui
        server
      end

      def handle(req, res)
        res['Content-Type'] = 'application/json'
        route = req.path
        method = req.request_method
        model = {id: @name, object: 'model', created: @created, owned_by: 'citron', loop_passes: loop_passes}
        result = case route
                 when '/health' then {status: 'ok'}
                 when '/props' then properties
                 when '/metrics'
                   return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                   res['Content-Type'] = 'text/plain; version=0.0.4; charset=utf-8'
                   store = cache_store
                   res.body = (store ? store.stats.prometheus(store.occupancy) : +'') + slot_metrics + Profile.prometheus
                   return
                 when '/tools' then []
                 when '/dashboard', '/dashboard/'
                   return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                   res['Content-Type'] = 'text/html; charset=utf-8'
                   res['Cache-Control'] = 'no-cache'
                   res.body = Dashboard.html
                   return
                 when '/stats' then Dashboard.stats(self, req.query)
                 when '/stats/requests'
                   return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                   return export_requests(req, res)
                 when '/slots' then slots
                 when '/v1/models' then {object: 'list', data: [model]}
                 when "/v1/models/#{@name}" then model
                 when '/v1/chat/completions', '/v1/completions'
                   return error(res, 405, 'Use POST') unless method == 'POST'
                   return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first.to_s.strip.downcase == 'application/json'
                   data = JSON.parse(request_body(req))
                   raise RequestError, 'expected a JSON object' unless data.is_a?(Hash)
                   return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                   return completion(req, res, data, route == '/v1/chat/completions')
                 else return error(res, 404, 'Unknown endpoint')
                 end
        return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
        res.body = JSON.generate(result)
      rescue TooLarge
        # A chunked body is cut off where it passed the limit.
        res.keep_alive = false if req['transfer-encoding'] && res.respond_to?(:keep_alive=)
        error(res, 413, 'Request body is too large')
      rescue JSON::ParserError
        error(res, 400, 'Invalid JSON')
      rescue LoopRefused => e
        res['Retry-After'] = '1' if e.status == 503
        error(res, e.status, e.message, e.code)
      rescue Scheduler::Closed
        error(res, 503, 'The server is shutting down', 'shutting_down')
      rescue Scheduler::Unavailable
        error(res, 503, 'No GPU could load the model', 'unavailable')
      rescue Scheduler::Full
        res['Retry-After'] = '1'
        error(res, 503, 'The server is busy; retry later', 'queue_full')
      rescue Scheduler::Cancelled, PromptCache::Cancelled
        # Cancelled by a shutdown, or the client is gone and reads nothing.
        return error(res, 503, 'The server is shutting down', 'shutting_down') if @closing
        error(res, 499, 'Client closed the request')
      rescue RequestError => e
        error(res, e.status, e.message, e.code, param: e.param, **e.details)
      rescue StandardError => e
        warn "citron: #{e.full_message}"
        error(res, 500, 'Inference failed')
      end

      private

      # The request body as UTF-8, invalid bytes replaced.
      def request_body(req)
        length = req['content-length'].to_i
        if length > MAX_BODY
          # Read and dropped first: a client still sending gets the reply, not
          # a reset. One far over the limit is not worth the wait.
          req.body { |_| } if length <= 4*MAX_BODY
          raise TooLarge
        end
        read = +''.b
        # WEBrick passes the body to the block; a whole body is also accepted.
        whole = req.body do |chunk|
          read << chunk
          raise TooLarge if read.bytesize > MAX_BODY
        end
        text = read.empty? ? whole.to_s.dup : read
        raise TooLarge if text.bytesize > MAX_BODY
        text.force_encoding(Encoding::UTF_8).scrub
      end

      # details: more fields for the error object, left out when nil.
      def error(res, status, message, code = nil, **details)
        res.status = status
        type = status >= 500 ? 'server_error' : 'invalid_request_error'
        res.body = JSON.generate(error: {message: message, type: type, code: code, **details.compact})
      end
    end
  end
end
