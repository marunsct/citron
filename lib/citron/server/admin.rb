require 'json'
require 'uri'
require_relative '../compute'
require_relative '../devices'

module Citron
  class Server
    features << 'admin_gpus'

    # Taking a GPU out of service and bringing it back while the server runs:
    #
    #   GET  /admin/gpus
    #   POST /admin/gpus/INDEX/drain    (?force=1: the last one, too)
    #   POST /admin/gpus/INDEX/resume
    #
    # A drained GPU takes no request. Once those it runs have ended, its
    # conversations wait in the shared store, where the other GPUs find them,
    # and its memory is free. Both answer at once with the state the GPU is in;
    # what follows happens on a thread of its own (docs/operations.md).
    module Admin
      # Whether requests for a path end in #admin.
      def self.path?(path) = path.start_with?('/admin/')

      private

      def admin(req, res)
        return unless admin?(req, res)
        method, path = req.request_method, req.path.chomp('/')
        if path == '/admin/gpus'
          return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
          return res.body = JSON.generate(gpu_reports(replicas))
        end
        name, action = path.match(%r{\A/admin/gpus/(\w+)/(drain|resume)\z})&.captures
        return error(res, 404, 'Unknown endpoint') unless action
        return error(res, 405, 'Use POST') unless method == 'POST'
        # A web page cannot send this type to another site unasked.
        unless req['content-type'].to_s.split(';').first.to_s.strip.downcase == 'application/json'
          return error(res, 415, 'Expected application/json', 'invalid_request')
        end
        replica = replicas.find { |r| gpu_names(r).include?(name) }
        return error(res, 404, "This server has no GPU #{name}; GET /admin/gpus lists them", 'not_found') unless replica
        force = URI.decode_www_form(req.query_string.to_s).to_h['force'] == '1'
        message, code = action == 'drain' ? drain_gpu(replica, force) : resume_gpu(replica)
        return error(res, code == 'shutting_down' ? 503 : 409, message, code) if message
        res.status = 202
        res.body = JSON.generate(gpu_reports([replica]).first)
      end

      # Whether the request may use /admin; answers it if not. With
      # --admin-token its bearer may, from anywhere, and nobody else. Without
      # one, this machine may (#local?), and --api-key was asked for before
      # (Auth#admit).
      def admin?(req, res)
        unless @admin_token
          return true if local?(req)
          count_refusal('unauthorized')
          who = Array(@allow_host).empty? ? 'Only for this machine; start the server' : 'A server with --allow-host may be behind a proxy; start it'
          error(res, 403, "#{who} with --admin-token to allow others", 'unauthorized')
          return false
        end
        given = req['authorization'].to_s[/\ABearer +(\S+) *\z/i, 1]
        return true if given && same_key?(given, @admin_token)
        count_refusal('unauthorized')
        res['WWW-Authenticate'] = 'Bearer'
        error(res, 401, 'Expected the admin token: Authorization: Bearer TOKEN', 'unauthorized')
        false
      end

      # What stands in the way ([message, code]), or nil: the GPU is on its way out.
      def drain_gpu(replica, force)
        refused = service_lock.synchronize do
          next closing_refusal if @closing
          if replica.in_service? && !force && replicas.none? { |other| other.ready? && !other.equal?(replica) }
            next ["#{replica.label} is the only one ready to serve; add ?force=1 to drain it all the same", 'last_gpu']
          end
          next if replica.draining? || replica.drained?
          next stopped_refusal(replica) unless replica.drain
          in_background { empty_gpu(replica) }
          nil
        end
        settle(replica) unless refused
        refused
      end

      def resume_gpu(replica)
        refused = service_lock.synchronize do
          next closing_refusal if @closing
          next if replica.in_service?
          next stopped_refusal(replica) unless replica.resume
          in_background do
            # One model loads at a time (Boot#load_replicas).
            load_lock.synchronize { replica.load unless @closing }
            settle(replica)
          end
          nil
        end
        # In service again: requests may wait for it to load.
        settle(replica) unless refused
        refused
      end

      def closing_refusal = ['The server is shutting down', 'shutting_down']
      def stopped_refusal(replica) = ["The thread of #{replica.label} has stopped; restart the server", 'gpu_stopped']

      # Let the requests on a draining GPU end, then free it, unless it was
      # resumed meanwhile or the server closes.
      def empty_gpu(replica)
        gave_up = -> { @closing || !replica.draining? }
        replica.unload if @scheduler.wait_idle(replica.index, &gave_up) && !gave_up.call
      end

      # Under @service_lock.
      def in_background(&work)
        @admin_tasks = admin_tasks.select(&:alive?) << Thread.new do
          Thread.current.name = 'citron-admin'
          work.call
        rescue StandardError => e
          warn "citron: #{e.full_message}"
        end
      end

      # The threads that #close waits for.
      def admin_tasks = @admin_tasks || []

      # The names that /admin/gpus/NAME takes.
      def gpu_names(replica) = [gpu_name(replica), replica.gpu_index || gpu_plan(replica)&.[](:gpu)].compact.map(&:to_s)
      def gpu_plan(replica) = @plan&.at(replica.index)

      def gpu_reports(list)
        devices = begin
          Compute.devices
        rescue GpuError
          []
        end
        list.map do |r|
          plan = gpu_plan(r)
          device = devices.find { |d| d[:index] == (r.gpu_index || plan&.[](:gpu)) }
          {gpu: gpu_name(r), state: r.state, busy: @scheduler.active(r.index), slots: r.slots, n_ctx: r.capacity,
           vram: {planned: plan&.[](:total), used: device && Devices.in_use(device)}.compact, error: (r.error&.message if r.failed?)}.compact
        end
      end
    end
  end
end
