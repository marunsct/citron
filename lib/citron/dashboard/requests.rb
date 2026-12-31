module Citron
  module Dashboard
    # What the records of a window's requests say together: where their time
    # went, why the cache missed, and which conversations they were part of.
    module Requests
      extend self

      # The terms of a request's time (docs/observability.md), in order.
      TERMS = %w[parse queue lost move gpu_wait setup prefill_own prefill_blocked decode_own decode_blocked tail].freeze
      BEFORE_FIRST_TOKEN = TERMS.first(8).freeze
      # Rows of each list in a report.
      ROWS = 50
      # Conversations named in a row about misses.
      NAMED = 3

      FIELDS = %w[v parse_ms queue_ms lost_ms move_ms gpu_wait_ms setup_ms prefill_ms prefill_own_ms decode_ms decode_own_ms tail_ms].freeze

      # The milliseconds of each of TERMS, or nil for a record without them.
      def terms(record)
        version, parse, queue, lost, move, gpu_wait, setup, prefill, read, decode, wrote, tail = record.values_at(*FIELDS)
        return unless version && prefill
        lost, decode = lost.to_f, decode.to_f
        read = prefill if read.nil? || read > prefill
        wrote = decode if wrote.nil? || wrote > decode
        queue = queue.to_f-lost
        [parse.to_f, queue.negative? ? 0.0 : queue, lost, move.to_f, gpu_wait.to_f, setup.to_f, read, prefill-read, wrote, decode-wrote, tail.to_f]
      end

      # #terms of every record that has them, by the record itself.
      def all_terms(requests) = requests.each_with_object({}.compare_by_identity) { |r, all| (t = terms(r)) && all[r] = t }

      # The sum of each of fields.
      def sums(records, fields) = records.empty? ? fields.map { 0.0 } : records.map { |r| r.values_at(*fields) }.transpose.map { |values| values.compact.sum(0.0) }

      # Each term's share of the time of all requests together, or nil. The
      # ones that were cancelled or failed took their time too.
      def time_share(all) = share(TERMS, all.values)

      # Of the slowest twentieth to its first token: how slow, and what the
      # time before that token went to. nil if there are too few to say.
      def slow_first_tokens(done, all)
        list = done.select { |r| r['ttft_ms'] && all[r] }
        return if list.size < 20
        least = list.map { |r| r['ttft_ms'] }.sort[(0.95*(list.size-1)).ceil]
        slow = list.select { |r| r['ttft_ms'] >= least }
        {ttft_ms: least, requests: slow.size, share: share(BEFORE_FIRST_TOKEN, slow.map { |r| all[r].first(BEFORE_FIRST_TOKEN.size) })}
      end

      # Tokens that requests held at their end: how large slots have to be.
      def contexts(done)
        sizes = done.filter_map { |r| r['context_peak'] }.sort
        return if sizes.empty?
        {p50: sizes[(sizes.size-1)/2], p99: sizes[(0.99*(sizes.size-1)).round], max: sizes.last}
      end

      # The most tokens that any of them held or brought, whatever became of
      # it: a slot smaller than that would have refused it or cut it off.
      def largest(requests) = requests.map { |r| [r['context_peak'].to_i, r['prompt_tokens'].to_i + r['generated_tokens'].to_i].max }.max

      # Requests that the cache did not serve whole, by what changed and in
      # which kind of message; the most tokens lost first. Records of older
      # servers have no cause: they are listed by their reason.
      def misses(requests)
        missed = requests.select { |r| r['cache_cause'] ? r['cache_cause'] != 'none' : r['cache_reason'] && r['cache_reason'] != 'hit' }
        rows = missed.group_by { |r| [r['cache_cause'], r['cache_cause'] ? nil : r['cache_reason'], *r['cache_part']&.values_at('role', 'tool')] }.map do |(cause, reason, role, tool), list|
          keys = list.filter_map { |r| r['key'] }.tally
          {cause: cause, reason: reason, role: role, tool: tool, requests: list.size, lost_tokens: (list.sum { |r| r['cache_lost_tokens'].to_i } if cause),
           prefill_tokens: list.sum { |r| r['prefill_tokens'].to_i }, keys: keys.sort_by { |key, n| [-n, key] }.first(NAMED).map(&:first), key_count: keys.size}.compact
        end
        rows.sort_by { |row| [-row[:lost_tokens].to_i, -row[:requests]] }.first(ROWS)
      end

      # One row for each value of field (key or label), those that lost the
      # most tokens to misses first. [rows, how many there are].
      def groups(requests, field, all)
        grouped = requests.group_by { |r| r[field] }
        grouped.delete(nil)
        rows = grouped.map { |name, list| [list.sum { |r| r['cache_lost_tokens'].to_i }, list.sum { |r| r['prompt_tokens'].to_i }, name, list] }
        [rows.max_by(ROWS) { |lost, prompt, *| [lost, prompt] }.map { |lost, _, name, list| group(field, name, list, lost, all) }, rows.size]
      end

      private

      def group(field, name, list, lost, all)
        done = list.select { |r| r['status'] == 'ok' }
        prompt, cached, generated, reasoning = sums(done, %w[prompt_tokens cached_tokens generated_tokens reasoning_tokens]).map(&:to_i)
        spent = done.filter_map { |r| all[r] }
        time = spent.sum(&:sum)
        causes = done.each_with_object(Hash.new(0)) { |r, sum| sum[r['cache_cause']] += r['cache_lost_tokens'].to_i if r['cache_cause'] && r['cache_cause'] != 'none' }
        {field.to_sym => name, other(field) => list.filter_map { |r| r[other(field).to_s] }.uniq.first(NAMED), requests: list.size, failed: list.size-done.size,
         last: list.last['t'], prompt_tokens: prompt, hit_rate: (cached.fdiv(prompt).round(4) if prompt.positive?), lost_tokens: lost,
         cause: causes.max_by { |_, n| n }&.first, ttft_ms: percentiles(done.filter_map { |r| r['ttft_ms'] }),
         blocked_share: (spent.sum { |t| t[7]+t[9] }.fdiv(time).round(4) if time.positive?), generated_tokens: generated,
         reasoning_share: (reasoning.fdiv(generated).round(4) if generated.positive?),
         length_caps: done.count { |r| r['finish_reason'] == 'length' }}.compact
      end

      def other(field) = field == 'key' ? :label : :key
      def percentiles(values) = Dashboard.percentiles(values)&.slice(:p50, :p95)

      def share(names, rows)
        return if rows.empty?
        sums = rows.transpose.map(&:sum)
        total = sums.sum
        names.zip(sums).to_h { |name, ms| [name, ms.fdiv(total).round(4)] } if total.positive?
      end
    end
  end
end
