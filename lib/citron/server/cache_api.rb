require 'digest'
require 'json'
require_relative '../cache_miss'
require_relative '../errors'

module Citron
  class Server
    features << 'cache_release' << 'cache_pin' << 'cache_pin_tokens'

    # What a client may tell the prompt cache, and ask it: requests of its
    # own under /v1/cache, and the citron.cache_pin field of a completion.
    module CacheApi
      private

      # POST /v1/cache/release {"prompt_cache_key": KEY}: the conversations of
      # KEY are finished. Their parked histories go, and those still in a GPU
      # slot are the first to make way.
      def release_cache(req, res)
        return error(res, 405, 'Use POST') unless req.request_method == 'POST'
        data = json_body(req, res) or return
        key = data.fetch('prompt_cache_key') { req['x-conversation-id'] }
        unless key.is_a?(String) && !key.empty?
          raise RequestError.new('prompt_cache_key must be a nonempty string', param: 'prompt_cache_key')
        end
        store = cache_store
        freed = store ? store.release([key, PromptCache.loop_key(key, Qwen4Verifier::LOOPS)]) : {released: 0, bytes: 0}
        res.body = JSON.generate(freed)
      end

      # citron's own request fields, or {}; those it does not know are ignored.
      def extensions(data)
        fields = data.fetch('citron', {})
        raise RequestError.new('citron must be an object', param: 'citron') unless fields.is_a?(Hash)
        pin = fields.fetch('cache_pin', false)
        unless [true, false].include?(pin) || (pin.is_a?(Integer) && pin.positive?)
          raise RequestError.new('citron.cache_pin must be boolean or a positive number of tokens', param: 'citron.cache_pin')
        end
        raise RequestError.new('citron.label must be a string', param: 'citron.label') unless [nil, String].any? { |type| type === fields['label'] }
        fields
      end

      # What the client calls a request, to find it in the request log: the
      # X-Citron-Label header, citron.label or OpenAI's user, whichever comes
      # first. Printable characters, at most LABEL_LENGTH of them.
      def label_of(data, headers)
        own = data['citron']
        label = [headers['x-citron-label'], (own['label'] if own.is_a?(Hash)), data['user']].find { |text| text.is_a?(String) && !text.strip.empty? }
        return unless label
        label = label.dup.force_encoding(Encoding::UTF_8).scrub('').gsub(/[^[:print:]]/, '').strip[0, LABEL_LENGTH]
        label unless label.empty?
      end

      LABEL_LENGTH = 64

      # The tokens of a prompt that citron.cache_pin keeps for every
      # conversation that opens the same way: all but the reply's opening,
      # which other conversations do not share. asked: the field; a number is
      # the most tokens to keep, for an opening that ends inside a message.
      def pin_position(ids, parts, asked = true)
        whole = parts&.reply_at(ids) || ids.size-1
        asked == true ? whole : [asked, whole].min
      end

      # A JSON object that a request brings, or nil once it was answered.
      def json_body(req, res)
        unless req['content-type'].to_s.split(';').first.to_s.strip.downcase == 'application/json'
          error(res, 415, 'Expected application/json', 'invalid_request')
          return
        end
        data = JSON.parse(request_body(req))
        raise RequestError, 'expected a JSON object' unless data.is_a?(Hash)
        data
      end

      # GET /stats/misses/text: the text around the last cache misses, newest
      # first (--cache-explain-text). It quotes prompts, so only this
      # machine may read it, as it may use /admin (#local?).
      def miss_texts(req, res)
        return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(req.request_method)
        texts = cache_store&.stats&.texts
        return error(res, 404, 'Start the server with --cache-explain-text to keep the text around cache misses') unless texts
        return error(res, 403, 'Only readable from this machine') unless local?(req)
        list = texts.to_a.map do |miss|
          key = miss[:key]&.delete_suffix("\0loop#{Qwen4Verifier::LOOPS}")
          {t: miss[:t], key: key && Digest::SHA256.hexdigest(key)[0, 8], cache_cause: miss[:cause], cache_part: miss[:part],
           cache_diverged_at: miss[:at], **%i[before old new].to_h { |side| [side, prompt_text(miss[side])] }}
        end
        res['Cache-Control'] = 'no-store'
        res.body = JSON.generate(list)
      end

      LOOPBACK = /\A(?:127(?:\.\d+){3}|::1|::ffff:127(?:\.\d+){3})\z/
      PROXY_HEADERS = %w[x-forwarded-for x-forwarded-host x-forwarded-proto x-real-ip forwarded via].freeze
      LOCAL_HOST = /\A(?:localhost|127(?:\.\d+){3}|\[::1\])(?::\d+)?\z/i

      # Whether a request comes from this machine. A web page that made its
      # own name resolve to this address still sends that name as Host. A
      # reverse proxy on this machine looks like it too, unless it says whom it
      # speaks for; with --allow-host there is one, whatever it says.
      def local?(req)
        address = req.respond_to?(:peeraddr) ? req.peeraddr&.last.to_s : ''
        LOOPBACK.match?(address) && LOCAL_HOST.match?(req['host'].to_s) && Array(@allow_host).empty? && PROXY_HEADERS.none? { |name| req[name] }
      end
    end
  end
end
