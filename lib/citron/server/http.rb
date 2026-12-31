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

    # Completion routes: the prefix of their requests' names, and the method that
    # serves them.
    COMPLETIONS = {'/v1/messages' => ['msg', :messages], '/v1/responses' => ['resp', :responses]}.freeze

    # The listener: routes, request bodies and how failures are answered.
    module Http
      # ui: the directory of the chat UI, or nil to serve without one.
      def http(host, port, ui)
        server = Listener.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
          DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
            'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
        @host_names = own_names(host)
        server.admit = ->(req, res) { admit(req, res) }
        %w[/v1 /props /slots /health /tools /metrics /stats /dashboard /admin /tokenize /detokenize /apply-template /api/hello].each do |prefix|
          server.mount_proc(prefix) { |req,res| handle(req,res) }
        end
        server.mount_proc('/') { |req,res| handle(req,res) } unless ui
        server
      end

      def handle(req, res)
        dispatch(req, res).tap { in_its_own_words(req, res) }
      end

      def dispatch(req, res)
        res['Content-Type'] = 'application/json'
        route = req.path
        method = req.request_method
        # What is known of a completion request, once it is one.
        call = nil
        model = {id: @name, object: 'model', created: @created, owned_by: 'citron', loop_passes: loop_passes}
        result = case route
                 when '/health' then res.status, body = health; body
                 when '/props' then properties
                 when '/metrics'
                   return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                   res['Content-Type'] = 'text/plain; version=0.0.4; charset=utf-8'
                   store = cache_store
                   res.body = (store ? store.stats.prometheus(store.occupancy) : +'') + slot_metrics + reply_stats.prometheus + metrics.prometheus + Profile.prometheus
                   return
                 when '/tools' then []
                 when '/dashboard', '/dashboard/'
                   return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                   res['Content-Type'] = 'text/html; charset=utf-8'
                   res['Cache-Control'] = 'no-cache'
                   # No other site may show the page in a frame, and lead a
                   # visitor to press its buttons.
                   res['Content-Security-Policy'] = Dashboard::POLICY
                   res.body = Dashboard.html
                   return
                 when '/stats' then Dashboard.stats(self, req.query)
                 when Stats.method(:path?) then return serve_stats(req, res)
                 when '/slots' then slots
                 when Admin.method(:path?) then return admin(req, res)
                 when '/v1/cache/release' then return release_cache(req, res)
                 when '/v1/models' then {object: 'list', data: [@name, *@model_alias].map { |id| model.merge(id: id) }}
                 when '/api/hello' then {}
                 when '/tokenize' then return tokenize(req, res)
                 when '/detokenize' then return detokenize(req, res)
                 when '/apply-template' then return apply_template(req, res)
                 when '/v1/messages/count_tokens' then return count_message_tokens(req, res)
                 when '/v1/messages', '/v1/responses'
                   return error(res, 405, 'Use POST') unless method == 'POST'
                   prefix, serve = COMPLETIONS.fetch(route)
                   call = open_call(req, prefix)
                   # Anthropic's clients look for it under the second name.
                   res['X-Request-Id'] = res['Request-Id'] = call.id
                   data = completion_body(req, res, call) or return
                   return send(serve, req, res, data, call)
                 when '/v1/chat/completions', '/v1/completions'
                   return error(res, 405, 'Use POST') unless method == 'POST'
                   call = open_call(req, route == '/v1/chat/completions' ? 'chatcmpl' : 'cmpl')
                   res['X-Request-Id'] = call.id
                   data = completion_body(req, res, call) or return
                   return completion(req, res, data, route == '/v1/chat/completions', call)
                 when '/v1/chat/completions/control' then return control(req, res)
                 else
                   name = route.delete_prefix('/v1/models/')
                   return error(res, 404, 'Unknown endpoint') unless route.start_with?('/v1/models/') && served?(name)
                   model.merge(id: name)
                 end
        return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
        res.body = JSON.generate(result)
      rescue TooLarge
        # A chunked body is cut off where it passed the limit.
        res.keep_alive = false if req['transfer-encoding'] && res.respond_to?(:keep_alive=)
        decline(res, call, 413, 'Request body is too large', 'request_too_large')
      rescue JSON::ParserError
        decline(res, call, 400, 'Invalid JSON', 'invalid_request')
      rescue LoopRefused => e
        res['Retry-After'] = retry_after(1) if e.status == 503
        decline(res, call, e.status, e.message, e.code)
      rescue Scheduler::Closed
        decline(res, call, 503, 'The server is shutting down', 'shutting_down')
      rescue Scheduler::Unavailable => e
        # A GPU that failed is tried again soon, unless --gpu-retry is 0 or
        # its thread is gone.
        res['Retry-After'] = GPU_RETRY_SOON.to_s if @gpu_retry&.positive? && replicas.any?(&:retryable?)
        decline(res, call, 503, unavailable_message(e), 'unavailable')
      rescue Scheduler::Full
        res['Retry-After'] = retry_after
        decline(res, call, 503, 'The server is busy; retry later', 'queue_full')
      rescue Scheduler::Cancelled, PromptCache::Cancelled
        # Cancelled by a shutdown, or the client is gone and reads nothing.
        return error(res, 503, 'The server is shutting down', 'shutting_down', request_id: call&.id) if @closing
        error(res, 499, 'Client closed the request')
      rescue PromptCache::Stale
        # Not this request's fault, and the GPU is being set up again.
        res['Retry-After'] = '2'
        error(res, 503, 'The GPU was reset; retry the request', 'gpu_reset', request_id: call&.id)
      rescue RequestError => e
        call.prompt_tokens ||= e.details[:prompt_tokens] if call
        decline(res, call, e.status, e.message, e.code, param: e.param, **e.details)
      rescue StandardError => e
        warn "citron: #{call ? "#{call.id}: " : ''}#{e.full_message}"
        error(res, 500, 'Inference failed', request_id: call&.id)
      end

      private

      def unavailable_message(e) = e.is_a?(Router::NoRoom) ? e.message : 'No GPU is in service'

      # The fields of a completion request, or nil once it was turned away.
      def completion_body(req, res, call)
        unless req['content-type'].to_s.split(';').first.to_s.strip.downcase == 'application/json'
          decline(res, call, 415, 'Expected application/json', 'invalid_request')
          return
        end
        data = JSON.parse(request_body(req))
        raise RequestError, 'expected a JSON object' unless data.is_a?(Hash)
        # Of the client's own fields: the mappers keep only what a reply depends on.
        call.label = label_of(data, req)
        return data if data['model'].nil? || served?(data['model'])
        decline(res, call, 404, 'Unknown model', 'model_not_found')
        nil
      end

      # Whether requests may ask for that model. All get the same one.
      def served?(model) = model == @name || !!@model_alias&.include?(model)

      # An error as clients of the route expect it.
      def in_its_own_words(req, res)
        return unless res.status.to_i >= 400 && res.body.is_a?(String) && !res.body.empty?
        body = case req.path
               when '/v1/messages', '/v1/messages/count_tokens' then Messages.envelope(res.status, JSON.parse(res.body)['error'])
               when '/v1/responses' then {error: Responses.envelope(JSON.parse(res.body)['error'])}
               end
        res.body = JSON.generate(body) if body
      end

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

      # Turn a request away: as #error, and counted if it is a completion.
      def decline(res, call, status, message, code, **details)
        refuse(call, status, code)
        details[:request_id] = call.id if call && status >= 500
        error(res, status, message, code, **details)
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
