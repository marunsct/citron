require_relative 'cache_miss'

module Citron
  # Prompt cache counters for a whole server: every replica of the model
  # shares one, through its SessionStore. They only observe; nothing here
  # changes what the cache keeps or reuses.
  #
  # Each request records how its prompt was served (Outcome): the path the
  # cached tokens came from, and why it was not a full hit.
  class CacheStats
    # path: where the reused tokens came from.
    #   live:   the conversation resident in the request's GPU slot
    #   parked: an entry of the shared store (host RAM or spill file)
    #   pin:    a pinned shared opening
    #   shared: a parked conversation of another key, or of another agent of
    #           the same key, that opens the same way (copied; it stays in
    #           the store)
    #   disk:   an entry the last run wrote to disk (--cache-disk)
    #   none:   nothing reused
    PATHS = %w[live parked pin shared disk none].freeze
    # reason: why the prompt was or was not served whole.
    #   hit:                     the whole cached history was reused
    #   diverged:                the prompt differs from the history at
    #                            diverged_at; restored_at is the checkpoint
    #                            the recurrent state went back to
    #   tools_or_effort_changed: as diverged, but none of the key's recent
    #                            requests had this reasoning effort and tool
    #                            list (agents sharing a key each have theirs)
    #   key_busy:                another request was using this key
    #   evicted:                 this key's parked entry was evicted, or a
    #                            failure of its GPU took the one in a slot
    #   key_not_found:           nothing held for this key
    #   no_key:                  no key and no cached history shares the prompt
    #   cache_prompt_false:      the request turned reuse off
    REASONS = %w[hit diverged tools_or_effort_changed key_busy evicted key_not_found no_key cache_prompt_false].freeze
    # count:    more parked entries than the session limit
    # bytes:    the byte budget
    # replaced: a newer park of the same key
    # shadow:   a background copy dropped for room
    # pin:      a pin dropped for room or beyond the pin limit
    EVICTIONS = %w[count bytes replaced shadow pin].freeze

    # Who held the opening that a request prefilled again.
    HOLDERS = %w[same_gpu_idle same_gpu_busy other_gpu].freeze

    # history: tokens of the history the prompt was compared with; cause
    # (CacheMiss::CAUSES) and part say what changed; lost: tokens prefilled
    # that the cache would have served had it not; pinned: where the request
    # asked for a pin, the tokens it holds (0: there is none); held: the
    # milliseconds it waited for another request to read an opening they share.
    Outcome = Struct.new(:path, :reason, :diverged_at, :restored_at, :recomputed, :discarded, :history, :cause, :part, :lost, :pinned, :held) do
      def to_h
        h = {cache_path: path, cache_reason: reason}
        h.merge!(cache_diverged_at: diverged_at, cache_restored_at: restored_at) if diverged_at
        h.merge!(cache_cause: cause, cache_lost_tokens: lost.to_i) if cause
        h[:cache_part] = part if part
        h[:cache_pinned_tokens] = pinned if pinned
        h[:cache_held_ms] = held if held
        h
      end

      def describe
        text = "#{path}, #{reason.tr('_', ' ')}"
        text << format(' at %d, restored %d', diverged_at, restored_at) if diverged_at
        text
      end
    end

    # Keys remembered for miss reasons (last header, evictions).
    KEYS = 4096

    def initialize
      @lock = Mutex.new
      @paths = PATHS.to_h { |p| [p, 0] }
      @reasons = REASONS.to_h { |r| [r, 0] }
      @evictions = EVICTIONS.to_h { |e| [e, 0] }
      @counts = Hash.new(0)
      @headers = {}
      @evicted = {}
      @lost = CacheMiss::CAUSES.to_h { |c| [c, 0] }
      @duplicated = HOLDERS.to_h { |h| [h, 0] }
      # Tokens of each key's last evicted history.
      @evicted_tokens = {}
      @in_flight = Hash.new(0)
    end

    # CacheMiss::Texts that keep the text around each miss
    # (--cache-explain-text), or nil.
    attr_accessor :texts

    # A request with key starts using the cache; true if another request
    # with the same key is still running (on any replica).
    def begin_key(key)
      return false unless key
      @lock.synchronize { (@in_flight[key] += 1) > 1 }
    end

    def end_key(key)
      return unless key
      @lock.synchronize { @in_flight.delete(key) if (@in_flight[key] -= 1) <= 0 }
    end

    # Whether more than one request with key is running.
    def several?(key) = @lock.synchronize { @in_flight.fetch(key, 0) > 1 }

    # Headers remembered per key: one for each agent that shares it, mostly.
    HEADERS = 4

    # Record header (a fingerprint of the reasoning effort and tools, nil
    # if unknown) for key; returns the distinct headers of its recent
    # requests, most recent first, or nil for a key not seen before.
    def swap_header(key, header)
      return unless key
      @lock.synchronize do
        previous = @headers.delete(key)
        @headers[key] = ([header] + (previous || []).reject { |h| h == header }).first(HEADERS)
        @headers.shift while @headers.size > KEYS
        previous
      end
    end

    # The cause key's parked entry was evicted for, forgetting it.
    def take_evicted(key) = key && @lock.synchronize { @evicted.delete(key) }

    # tokens: how long the entry's history was.
    def evicted(cause, key = nil, tokens = nil)
      @lock.synchronize do
        @evictions[cause] += 1
        forget(key, cause, tokens) if key
      end
    end

    # A GPU failed while key's conversation of so many tokens was in a slot.
    def lost(key, tokens)
      @lock.synchronize { forget(key, 'failure', tokens) } if key
    end

    private def forget(key, cause, tokens)
      [@evicted, @evicted_tokens].each { |evicted| evicted.delete(key) }
      @evicted[key] = cause
      @evicted_tokens[key] = tokens if tokens
      [@evicted, @evicted_tokens].each { |evicted| evicted.shift while evicted.size > KEYS }
    end

    # How long the history was that key last lost (#evicted, #lost), forgetting
    # it; nil if none was.
    def take_evicted_tokens(key) = key && @lock.synchronize { @evicted_tokens.delete(key) }

    # Tokens a request prefilled although holder had them on a GPU.
    def duplicated(holder, tokens) = @lock.synchronize { @duplicated[holder] += tokens }

    def parked(key = nil)
      @lock.synchronize do
        @counts[:parks] += 1
        [@evicted, @evicted_tokens].each { |evicted| evicted.delete(key) } if key
      end
    end

    def count(name, n = 1) = @lock.synchronize { @counts[name] += n }

    # A finished request's time on the GPU: milliseconds of prefill and of
    # decode, tokens generated and how many of them were reasoning, and
    # whether a reasoning budget ended the reasoning.
    def generation(prefill_ms:, decode_ms:, tokens:, reasoning:, budget_ended: false)
      @lock.synchronize do
        @counts[:prefill_ms] += prefill_ms.to_f
        @counts[:decode_ms] += decode_ms.to_f
        @counts[:generated_tokens] += tokens.to_i
        @counts[:reasoning_tokens] += reasoning.to_i
        @counts[:budget_ends] += 1 if budget_ended
      end
    end

    def request(outcome, cached:, computed:)
      @lock.synchronize do
        @counts[:requests] += 1
        @counts[:cached_tokens] += cached
        @counts[:computed_tokens] += computed
        @counts[:recomputed_tokens] += outcome.recomputed.to_i
        @paths[outcome.path] += 1
        @reasons[outcome.reason] += 1
        @lost[outcome.cause] += outcome.lost.to_i if outcome.cause
        if outcome.discarded
          @counts[:divergences] += 1
          @counts[:discarded_tokens] += outcome.discarded
        end
        @counts[:key_busy] += 1 if outcome.reason == 'key_busy'
      end
    end

    # Tokens of all finished replies.
    def generated = @lock.synchronize { @counts[:generated_tokens] }

    # Totals as a plain hash; store: SessionStore#occupancy, if any.
    def to_h(store = nil)
      @lock.synchronize do
        c = @counts
        {requests: c[:requests],
         prompt_tokens: {cached: c[:cached_tokens], computed: c[:computed_tokens]},
         recomputed_tokens: c[:recomputed_tokens],
         paths: @paths.dup, reasons: @reasons.dup,
         parks: c[:parks], releases: c[:releases], thinned_checkpoints: c[:thinned_checkpoints], restores: c[:restores], branches: c[:branches], disk_restores: c[:disk_restores], disk_overflows: c[:disk_overflows], pin_restores: c[:pin_restores], moves: c[:moves],
         evictions: @evictions.dup,
         lost_tokens: @lost.except('none'), duplicate_opening_tokens: @duplicated.dup,
         divergences: c[:divergences], divergence_discarded_tokens: c[:discarded_tokens],
         key_busy: c[:key_busy], shared_restores: c[:shared_restores], opening_pins: c[:opening_pins], opening_holds: c[:opening_holds],
         generation: {prefill_seconds: (c[:prefill_ms]/1000.0).round(3), decode_seconds: (c[:decode_ms]/1000.0).round(3),
                      tokens: c[:generated_tokens], reasoning_tokens: c[:reasoning_tokens], budget_ends: c[:budget_ends]},
         **(store ? {store: store} : {})}
      end
    end

    # Prometheus text exposition (format 0.0.4).
    def prometheus(store = nil)
      h = to_h(store)
      out = +''
      metric = lambda do |name, type, help, samples|
        out << "# HELP citron_#{name} #{help}\n# TYPE citron_#{name} #{type}\n"
        samples.each do |labels, value|
          label = labels.empty? ? '' : "{#{labels.map { |k, v| %(#{k}="#{v}") }.join(',')}}"
          out << "citron_#{name}#{label} #{value}\n"
        end
      end
      metric.('prompt_cache_requests_total', 'counter', 'Requests that went through the prompt cache.', [[{}, h[:requests]]])
      metric.('prompt_tokens_total', 'counter', 'Prompt tokens, by whether they came from the cache or were computed.',
              h[:prompt_tokens].map { |source, n| [{source: source}, n] })
      metric.('prompt_cache_recomputed_tokens_total', 'counter',
              'Tokens recomputed because the restored checkpoint lies before the divergence position.', [[{}, h[:recomputed_tokens]]])
      metric.('prompt_cache_path_total', 'counter', 'Requests by where their cached tokens came from.',
              h[:paths].map { |path, n| [{path: path}, n] })
      metric.('prompt_cache_reason_total', 'counter', 'Requests by why the prompt was or was not served whole.',
              h[:reasons].map { |reason, n| [{reason: reason}, n] })
      metric.('prompt_cache_parks_total', 'counter', 'Conversations parked in the store.', [[{}, h[:parks]]])
      metric.('prompt_cache_restores_total', 'counter', 'Parked conversations restored to a GPU.', [[{}, h[:restores]]])
      metric.('prompt_cache_releases_total', 'counter', 'Keys whose conversations a client said were finished.', [[{}, h[:releases]]])
      metric.('prompt_cache_thinned_checkpoints_total', 'counter',
              'Checkpoints dropped from parked conversations to keep the conversations.', [[{}, h[:thinned_checkpoints]]])
      metric.('prompt_cache_disk_restores_total', 'counter', 'Conversations loaded from the disk tier.', [[{}, h[:disk_restores]]])
      metric.('prompt_cache_disk_overflows_total', 'counter',
              'Conversations evicted from RAM and written to the disk tier while the server ran.', [[{}, h[:disk_overflows]]])
      metric.('prompt_cache_branches_total', 'counter',
              'Requests that started another branch of their key and kept the existing one.', [[{}, h[:branches]]])
      metric.('prompt_cache_pin_restores_total', 'counter', 'Pinned openings restored to a GPU.', [[{}, h[:pin_restores]]])
      metric.('prompt_cache_shared_restores_total', 'counter',
              'Openings copied from a parked conversation that stays in the store.', [[{}, h[:shared_restores]]])
      metric.('prompt_cache_opening_pins_total', 'counter',
              'Pins made where two conversations with different keys stop sharing their opening.', [[{}, h[:opening_pins]]])
      metric.('prompt_cache_opening_holds_total', 'counter',
              'Requests that waited for another one to read the opening they share (--hold-openings).', [[{}, h[:opening_holds]]])
      g = h[:generation]
      metric.('prefill_seconds_total', 'counter', 'Seconds requests spent reading their prompts.', [[{}, g[:prefill_seconds]]])
      metric.('decode_seconds_total', 'counter', 'Seconds requests spent generating, from their first token to their last.',
              [[{}, g[:decode_seconds]]])
      metric.('generated_tokens_total', 'counter', 'Tokens generated, by phase.',
              [[{phase: 'reasoning'}, g[:reasoning_tokens]], [{phase: 'answer'}, g[:tokens] - g[:reasoning_tokens]]])
      metric.('reasoning_budget_ends_total', 'counter', 'Replies whose reasoning a reasoning budget ended.', [[{}, g[:budget_ends]]])
      metric.('prompt_cache_moves_total', 'counter', 'Idle conversations parked to move to another GPU.', [[{}, h[:moves]]])
      metric.('prompt_cache_evictions_total', 'counter', 'Store entries dropped, by cause.',
              h[:evictions].map { |cause, n| [{cause: cause}, n] })
      metric.('prompt_cache_divergences_total', 'counter', 'Requests whose prompt departs from their key\'s cached history.',
              [[{}, h[:divergences]]])
      metric.('prompt_cache_divergence_discarded_tokens_total', 'counter',
              'Cached tokens past the divergence position of those requests.', [[{}, h[:divergence_discarded_tokens]]])
      metric.('prompt_cache_lost_tokens_total', 'counter',
              'Prompt tokens computed again that the cache would have served had nothing changed, by what did.',
              h[:lost_tokens].map { |cause, n| [{cause: cause}, n] })
      metric.('prompt_cache_duplicate_opening_tokens_total', 'counter',
              'Prompt tokens computed while a conversation in another GPU slot held them or was computing them, by where it was.',
              h[:duplicate_opening_tokens].map { |holder, n| [{holder: holder}, n] })
      metric.('prompt_cache_key_busy_total', 'counter', 'Requests that arrived while another request used their key.',
              [[{}, h[:key_busy]]])
      if (s = h[:store])
        metric.('prompt_cache_store_bytes', 'gauge', 'Host bytes held by the prompt cache, by kind.',
                %i[parked shadow pin checkpoint].map { |kind| [{kind: kind}, s[:"#{kind}_bytes"]] })
        metric.('prompt_cache_store_entries', 'gauge', 'Entries held by the store, by kind.',
                %i[parked shadow pin].map { |kind| [{kind: kind}, s[:"#{kind}_entries"]] })
        if s.key?(:disk_bytes)
          metric.('prompt_cache_disk_bytes', 'gauge', 'Bytes of the disk tier.', [[{}, s[:disk_bytes]]])
          metric.('prompt_cache_disk_entries', 'gauge', 'Entries of the disk tier.', [[{}, s[:disk_entries]]])
        end
        metric.('prompt_cache_store_budget_bytes', 'gauge', 'Bytes the store may hold now.', [[{}, s[:budget_bytes]]])
        metric.('prompt_cache_store_limit_bytes', 'gauge', 'Most bytes the store may grow to.', [[{}, s[:limit_bytes]]])
        if s[:process_anon_bytes]
          metric.('process_anon_bytes', 'gauge', 'Anonymous memory of the server process (RssAnon).', [[{}, s[:process_anon_bytes]]])
        end
        if s[:host_available_bytes]
          metric.('host_memory_available_bytes', 'gauge', 'Memory the host has available (MemAvailable).', [[{}, s[:host_available_bytes]]])
        end
        if s[:host_floor_bytes]
          metric.('host_memory_floor_bytes', 'gauge', 'Available host memory the prompt cache leaves alone.', [[{}, s[:host_floor_bytes]]])
        end
      end
      out
    end
  end
end
