require 'digest'
require 'json'
require 'webrick'

module Citron
  class Server
    # Serves a request only if admit says so, which answers those it turns
    # away. Every path goes through here, the files of the chat UI included.
    class Listener < WEBrick::HTTPServer
      attr_writer :admit

      def service(req, res)
        super if @admit.call(req, res)
      end
    end

    # Who may use the server: --api-key and --check-host.
    module Auth
      # Names under which this machine calls itself.
      LOCAL_NAMES = %w[localhost 127.0.0.1 [::1]].freeze
      # Foreign host names that are logged, at most.
      HOSTS_LOGGED = 100

      # The key of --api-key or --api-key-file, or nil.
      def self.key(key, file)
        return key if file.nil?
        raise ArgumentError, 'give --api-key or --api-key-file, not both' if key
        File.read(file).strip.tap { |text| raise ArgumentError, 'the file of --api-key-file is empty' if text.empty? }
      rescue SystemCallError => e
        raise ArgumentError, "cannot read the file of --api-key-file: #{e.message}"
      end

      def self.loopback?(host) = host.match?(/\A(?:localhost|127(?:\.\d+){3}|::1|\[::1\])\z/i)

      private

      # Whether to serve a request; if not, it is answered. /health says
      # nothing worth a key, and monitors ask for it by many names. With
      # --admin-token, /admin asks for that instead (Admin#admin?): a request
      # has only one Authorization header, and the key is known to more people.
      def admit(req, res)
        return true if req.path == '/health'
        name = foreign_host(req)
        if name
          note_foreign_host(name)
          return deny(req, res, 421, 'This server does not go by that host name (see --allow-host)', 'host_not_allowed') if @check_host
        end
        return true if @api_key.nil? || (@admin_token && Admin.path?(req.path))
        return true if keys(req).any? { |key| same_key?(key, @api_key) }
        # Browsers then ask for a user name and a password.
        res['WWW-Authenticate'] = 'Basic realm="citron", charset="UTF-8"'
        deny(req, res, 401, 'A valid API key is needed', 'unauthorized')
      end

      def deny(req, res, status, message, code)
        count_refusal(code)
        res['Content-Type'] = 'application/json'
        error(res, status, message, code)
        in_its_own_words(req, res)
        false
      end

      # The keys a request brings: as a bearer token, as x-api-key, or, from a
      # browser or Prometheus, as the password of any user.
      def keys(req)
        kind, value = req['authorization'].to_s.strip.split(/\s+/, 2)
        given = case kind.to_s.downcase
                when 'bearer' then value
                when 'basic' then value.to_s.unpack1('m').split(':', 2)[1]
                end
        [given, req['x-api-key']].compact
      end

      # Takes as long wherever the two differ.
      def same_key?(given, key)
        a, b = [given, key].map { |text| Digest::SHA256.digest(text.b).bytes }
        a.zip(b).sum { |x, y| x ^ y }.zero?
      end

      # The host name that a request was sent to if it is none of ours, which
      # is how a web page that made its own name resolve to this machine
      # looks. An address of this machine is ours.
      def foreign_host(req)
        name = req['host'].to_s.strip.downcase.sub(/:\d*\z/, '').delete_suffix('.')
        return if name.empty? || @host_names.nil? || @host_names.include?(name)
        reached = (req.addr if req.respond_to?(:addr))&.last.to_s.delete_prefix('::ffff:').sub(/%.*/, '')
        name unless name.delete('[]') == reached
      end

      def note_foreign_host(name)
        first = tally_lock.synchronize do
          @foreign_hosts = @foreign_hosts.to_i+1
          seen = (@foreign_names ||= {})
          !seen.key?(name) && seen.size < HOSTS_LOGGED && seen[name] = true
        end
        return unless first
        warn "citron: a request came for the host name #{name[0, 100].inspect}, which #{@check_host ? 'was refused' : '--check-host would refuse'}; " \
             '--allow-host NAME accepts it'
      end

      def own_names(host) = [*LOCAL_NAMES, host.include?(':') && !host.start_with?('[') ? "[#{host}]" : host, *@allow_host].map(&:downcase)

      def auth_metrics
        "# HELP citron_foreign_host_requests_total Requests sent to a host name that is not this server's (--check-host refuses them).\n" \
          "# TYPE citron_foreign_host_requests_total counter\ncitron_foreign_host_requests_total #{@foreign_hosts.to_i}\n"
      end
    end
  end
end
