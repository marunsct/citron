require 'json'
require_relative 'advice'
require_relative 'errors'
require_relative 'dashboard/requests'
require_relative 'dashboard/timeline'
require_relative 'dashboard/usage'

module Citron
  # GET /dashboard and the numbers behind it that need more than a look at the
  # server: totals, rates and series over a window of the request log
  # (RequestLog). Server::Stats answers the requests for them.
  module Dashboard
    HTML = File.join(__dir__, 'dashboard.html')
    DEFAULT_MINUTES = 60
    BUCKETS = 60
    RECENT = 100
    # The page brings its own style and script and talks to this server alone.
    POLICY = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'; " \
             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'".freeze

    def self.html = File.read(HTML, encoding: 'UTF-8')

    # Answers that are kept for a while, so that open pages cost next to
    # nothing: a window of a day holds more than 10,000 requests, and while
    # Ruby adds them up the GPU threads wait for their next turn. A window
    # changes little in half a point of its charts, so it is good for as long,
    # or for longer if it took so much work that this would be more than SHARE
    # of a processor.
    class Cache
      # Requests that are added up in about a millisecond, so always anew.
      FEW = 200
      LEAST_SECONDS = 2.0
      SHARE = 0.0005
      # An answer that could not be made anew is good for so long again.
      RETRY_SECONDS = 10.0
      # Windows kept; pages ask for four.
      ENTRIES = 8

      # clock, work: seconds that passed, and that this thread worked.
      def initialize(clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }, work: -> { Process.clock_gettime(Process::CLOCK_THREAD_CPUTIME_ID) })
        @clock, @work, @lock, @entries = clock, work, Mutex.new, {}
      end

      # What the block gave for name last, or gives now: [value, requests that
      # it added up]. Callers who come meanwhile wait for the same answer. If
      # the block fails, its last answer stands; that has to say of when it is.
      # points: how many the window has where that shows.
      def fetch(name, minutes, points: BUCKETS)
        @lock.synchronize do
          value, till = @entries.delete([name, minutes])
          unless till && @clock.call < till
            started = @work.call
            begin
              value, requests = gently { yield }
              till = @clock.call + (requests <= FEW ? 0 : [LEAST_SECONDS, minutes*60.0/points/2, (@work.call-started)/SHARE].max)
            rescue StandardError => e
              raise unless till
              warn "citron: could not add up #{name} of #{minutes} minutes: #{e.message}"
              till = @clock.call + RETRY_SECONDS
            end
          end
          @entries[[name, minutes]] = [value, till]
          @entries.shift while @entries.size > ENTRIES
          value
        end
      end

      private

      # Ruby takes the lock from a thread that others wait for after 100 ms, or
      # sooner if its priority is low: half of that for each step down.
      def gently
        thread, before = Thread.current, Thread.current.priority
        thread.priority = -3
        yield
      ensure
        thread.priority = before
      end
    end

    # GET /stats. query: minutes (window, default 60, at most the log's
    # retention), recent (rows of finished requests, default 100).
    def self.stats(server, query = {})
      log = server.request_log
      minutes, recent = window(query)
      minutes = [minutes, (log.retention / 60).floor].min
      now = Time.now.to_f
      sums = server.stats_cache.fetch(:stats, minutes) do
        requests, snapshots, live, latest = read(server, now, minutes)
        [{summary: summary(requests, covered(server, now, minutes)), series: recent_series(requests, snapshots + [latest], live, now, minutes)}, requests.size]
      end
      {now: now.round(3), model: server.model_name, started_at: server.started_at.to_f.round(3),
       retention_hours: log.hours, log_dir: log.dir && File.basename(File.expand_path(log.dir)), logged: log.size,
       minutes: minutes, current: server.snapshot, live: server.live_requests, **sums,
       recent: log.records(since: now - minutes*60, type: 'request', limit: recent).reverse}
    end

    # GET /stats/window: everything that the page shows about a window. What
    # takes adding up all of its requests is as of at (Cache). The rest, which
    # says whether anything is wrong, is as of now.
    def self.report(server, query = {})
      minutes = [window(query).first, (server.request_log.retention / 60).floor].min
      sums = server.stats_cache.fetch(:window, minutes) do
        now = Time.now.to_f
        requests, snapshots, live, latest = read(server, now, minutes)
        [compute(server, now, minutes, requests, snapshots + [latest], live), requests.size]
      end
      window = {**sums.except(:cards, :day, :counted), **state(server, sums)}
      window[:advice] = Advice.for({**window, day: sums[:day]}, server.settings)
      window
    end

    # How the server is and what became of its slots, its refusals and its
    # memory in the window: from the counters, so that it costs next to nothing.
    # sums: #compute, some time ago; only what the log got since is looked at.
    def self.state(server, sums)
      now = Time.now.to_f
      from = now - sums[:minutes]*60
      refused, snapshots = (sums[:counted] + counted(server.request_log.records(since: sums[:at])))
                             .drop_while { |r| r['t'] < from-RequestLog::SNAPSHOT_SECONDS }.partition { |r| r['refusal'] }
      current = server.snapshot
      snapshots << JSON.parse(JSON.generate(t: now, **current))
      used = Usage.totals(snapshots, from)
      # The log has at most 60 refusals a minute, the counters have all.
      logged = refused.filter_map { |r| r['refusal'] if r['t'] >= from }.tally
      {now: now.round(3), health: server.health.last[:status], saturation: saturation(used, snapshots, sums[:cards]),
       refused: used[:refusals].merge(logged) { |_, *counts| counts.max }.sort_by { |_, n| -n }.to_h, evictions: used[:evictions].to_h,
       hardware: server.hardware, hardware_by: server.hardware_by, memory: snapshots.last.slice(*MEMORY).transform_keys(&:to_sym), current: current}
    end
    private_class_method :state

    # The records that #state looks at.
    def self.counted(records) = records.select { |r| r['refusal'] || r['type'] == 'snapshot' }
    private_class_method :counted

    def self.compute(server, now, minutes, requests, snapshots, live)
      done = requests.select { |r| r['status'] == 'ok' }
      window = {at: now.round(3), minutes: minutes, covered_seconds: covered(server, now, minutes).round}
      # Let the GPU threads in between.
      part = ->(name, value) { window[name] = value.tap { Thread.pass } }
      part.(:summary, summary(requests, window[:covered_seconds]))
      terms = Requests.all_terms(requests)
      part.(:time_share, Requests.time_share(terms))
      part.(:slow_first_tokens, Requests.slow_first_tokens(done, terms))
      part.(:contexts, Requests.contexts(done))
      part.(:day, day(server, now))
      part.(:cards, cards(done))
      part.(:counted, counted(server.request_log.records(since: now-(minutes+1)*60)).select { |r| r['t'] < window[:at] })
      part.(:misses, Requests.misses(requests))
      %w[key label].each do |field|
        rows, count = Requests.groups(requests, field, terms)
        part.(:"#{field}s", {count: count, rows: rows})
      end
      part.(:series, recent_series(requests, snapshots, live, now, minutes))
      window
    end
    private_class_method :compute

    DAY = 86_400

    # What says how large slots have to be, whatever the window: the size of
    # the largest request of the last 24 hours. seconds: how far back the log
    # goes of these; ran: for how many of them a server ran.
    def self.day(server, now)
      records = server.request_log.records(since: now-DAY)
      requests, snapshots = records.partition { |r| r['type'] == 'request' }
      {seconds: covered(server, now, DAY/60).round, ran: snapshots.size*RequestLog::SNAPSHOT_SECONDS, requests: requests.size, largest: Requests.largest(requests)}
    end
    private_class_method :day

    # Of the requests that each GPU finished: how many, and how fast the one in
    # the middle decoded. nil: of all.
    def self.cards(done)
      done.group_by { |r| r['gpu'] }.merge(nil => done).transform_values do |mine|
        {requests: mine.size, decode_per_second: percentiles(mine.filter_map { |r| r['decode_per_second'] if r['generated_tokens'].to_i > 1 })&.fetch(:p50)}
      end
    end
    private_class_method :cards

    MEMORY = %w[store_limit_bytes store_budget_bytes store_bytes host_available_bytes host_floor_bytes].freeze

    # The records of a window (the snapshots from a minute before it, to
    # compare with), the running requests, and a snapshot of now, as if logged.
    def self.read(server, now, minutes)
      log, from = server.request_log, now - minutes*60
      [log.records(since: from, type: 'request'), log.records(since: from-RequestLog::SNAPSHOT_SECONDS, type: 'snapshot'), server.live_requests,
       JSON.parse(JSON.generate(t: now, **server.snapshot))]
    end
    private_class_method :read

    # Seconds of the window that the log can speak for: a server that started
    # ten minutes ago has no hour.
    def self.covered(server, now, minutes)
      since = [server.started_at.to_f, server.request_log.oldest].compact.min
      [[now-since, minutes*60].min, 1.0].max
    end
    private_class_method :covered

    # The minutes and recent of a query.
    def self.window(query)
      minutes = query.key?('minutes') ? Float(query['minutes'], exception: false) : DEFAULT_MINUTES
      recent = Integer(query.fetch('recent', RECENT), exception: false)
      raise RequestError, 'minutes and recent must be numbers' unless minutes&.finite? && recent
      raise RequestError, 'minutes must be positive' unless minutes.positive?
      raise RequestError, 'recent must be nonnegative' if recent.negative?
      [minutes, recent]
    end

    SUMMED = %w[prompt_tokens cached_tokens prefill_tokens prefill_ms decode_ms generated_tokens reasoning_tokens cache_lost_tokens
                draft_n draft_accepted].freeze

    def self.summary(requests, seconds)
      done = requests.select { |r| r['status'] == 'ok' }
      prompt, cached, prefill_tokens, prefill_ms, decode_ms, generated, reasoning, lost, drafted, accepted = Requests.sums(done, SUMMED)
      own_ms = done.sum(0.0) { |r| r['prefill_own_ms'] || r['prefill_ms'] || 0 }
      decoded = done.select { |r| r['generated_tokens'].to_i > 1 && r['decode_ms'].to_f.positive? }
      # Records of older servers have no ttft_ms: the wait for the GPU is
      # missing from what stands in for it.
      first_token = done.map { |r| r['ttft_ms'] || r['queue_ms'].to_f + r['prefill_ms'].to_f }
      by_reason = done.group_by { |r| r['cache_reason'] || 'unknown' }
      {requests: requests.size, ok: done.size, statuses: requests.map { |r| r['status'] }.tally,
       prompt_tokens: prompt.to_i, cached_tokens: cached.to_i, prefill_tokens: prefill_tokens.to_i,
       cache_hit_rate: prompt.positive? ? (cached / prompt).round(4) : nil,
       full_hits: by_reason['hit'].to_a.size, lost_tokens: lost.to_i,
       prefill_seconds: (prefill_ms / 1000).round(1), decode_seconds: (decode_ms / 1000).round(1),
       prefill_per_second: prefill_ms.positive? ? (1000 * prefill_tokens / prefill_ms).round(1) : nil,
       prefill_own_per_second: own_ms.positive? ? (1000 * prefill_tokens / own_ms).round(1) : nil,
       decode_per_second: percentiles(decoded.map { |r| r['decode_per_second'].to_f }),
       generated_tokens: generated.to_i, reasoning_tokens: reasoning.to_i,
       generated_per_second: (generated / seconds).round(1),
       queue_ms: percentiles(done.map { |r| r['queue_ms'].to_f }),
       first_token_ms: percentiles(first_token), first_content_ms: percentiles(done.filter_map { |r| r['ttfc_ms'] }),
       duration_ms: percentiles(done.map { |r| r['duration_ms'].to_f }),
       draft_acceptance: drafted.positive? ? (accepted / drafted).round(3) : nil, draft_tokens: drafted.to_i,
       budget_ends: done.count { |r| r['budget_ended'] }, deadline_ends: done.count { |r| r['deadline'] }, stalled_requests: done.count { |r| r['stall_n'] },
       reasons: by_reason.transform_values(&:size),
       reason_tokens: by_reason.transform_values { |l| l.sum { |r| r['prefill_tokens'].to_i } },
       paths: done.map { |r| r['cache_path'] || 'unknown' }.tally,
       finish_reasons: done.map { |r| r['finish_reason'] || 'unknown' }.tally}
    end

    def self.percentiles(values)
      return nil if values.empty?
      sorted = values.sort
      at = ->(q) { sorted[((sorted.size - 1) * q).round].to_f.round(1) }
      {p10: at.(0.1), p50: at.(0.5), p90: at.(0.9), p95: at.(0.95), max: at.(1),
       mean: (sorted.sum(0.0) / sorted.size).round(1), n: sorted.size}
    end

    # How full the slots were, together and for each GPU of the server.
    # Shares are of the time that the counters cover. A GPU's phases are shares
    # of that time too, and what they leave out it was idle.
    def self.saturation(used, snapshots, cards)
      seconds, latest = used[:seconds], snapshots.last
      ratio = ->(part, whole) { part.fdiv(whole).round(4) if whole.to_f.positive? }
      gpus = latest['gpus'].map do |gpu|
        u = used[:gpus].fetch(gpu['label'], {})
        mine = cards[gpu['label']] || (latest['gpus'].one? ? cards[nil] : {requests: 0})
        rows = u[:rows].to_h.sort.to_h
        steps = rows.values.sum
        {gpu: gpu['label'], state: gpu['state'], slots: gpu['slots'], n_ctx: gpu['n_ctx'], requests: mine[:requests],
         busy_share: ratio.(u[:busy_slot_seconds], u[:slot_seconds]), full_share: ratio.(u[:full_seconds], seconds),
         phases: u[:phases].to_h { |phase, s| [phase, ratio.(s, seconds)] }, rows: rows,
         rows_mean: (rows.sum { |n, count| n*count }.fdiv(steps).round(2) if steps.positive?),
         decode_per_second: mine[:decode_per_second]}.compact
      end
      {seconds: seconds.round, gpus: gpus, reserved: latest['reserved_slots'], busy_share: ratio.(used[:gpus].sum { |_, u| u[:busy_slot_seconds] }, used[:gpus].sum { |_, u| u[:slot_seconds] }),
       all_full_share: ratio.(used[:all_full_seconds], seconds), queue_seconds: used[:queue_seconds].round(1), queue_mean: ratio.(used[:queue_seconds], seconds),
       queue_peak: snapshots.map { |s| s['queue_peak'] || s['queued'].to_i }.max}.compact
    end

    # #series over the last minutes. The buckets start at whole multiples of
    # their width, so that a chart does not wobble from one answer to the next;
    # the last one is still going on.
    def self.recent_series(requests, snapshots, live, now, minutes)
      width = minutes*60.0/BUCKETS
      to = (now/width).floor*width + width
      series(requests, snapshots, to - minutes*60, to, now: now, live: live)
    end
    private_class_method :recent_series

    # BUCKETS equal buckets from `from` to `to`: requests finished, tokens
    # prefilled and generated per second (each request's tokens spread over
    # the time it spent on them, so a long reply is not one spike), the
    # token cache hit rate of the prompts finished, and the mean slots in use
    # and requests waiting, from the minute snapshots.
    # now: where the time ends that has passed, inside the last bucket. live:
    # Stats#live_requests, whose tokens so far count.
    def self.series(requests, snapshots, from, to, now: to, live: [])
      width = (to - from) / BUCKETS
      zero = -> { Array.new(BUCKETS, 0.0) }
      finished, generated, prefilled, prompt, cached = Array.new(5) { zero.() }
      spread = lambda do |into, tokens, start, stop|
        return unless tokens.positive?
        if stop <= start
          i = ((stop - from) / width).floor
          into[i] += tokens if i.between?(0, BUCKETS - 1)
          return
        end
        rate = tokens / (stop - start)
        first = [((start - from) / width).floor, 0].max
        last = [((stop - from) / width).floor, BUCKETS - 1].min
        (first..last).each do |i|
          lo = [start, from + i * width].max
          hi = [stop, from + (i + 1) * width].min
          into[i] += rate * (hi - lo) if hi > lo
        end
      end
      requests.each do |r|
        next if r['status'] == 'refused' # It never ran.
        t = r['t'].to_f
        i = [((t - from) / width).floor, BUCKETS - 1].min
        finished[i] += 1 unless i.negative?
        next unless r['status'] == 'ok'
        unless i.negative?
          prompt[i] += r['prompt_tokens'].to_f
          cached[i] += r['cached_tokens'].to_f
        end
        decoded = t - r['tail_ms'].to_f / 1000
        decode_start = decoded - r['decode_ms'].to_f / 1000
        spread.(generated, r['generated_tokens'].to_f, decode_start, decoded)
        spread.(prefilled, r['prefill_tokens'].to_f, decode_start - r['prefill_ms'].to_f / 1000, decode_start)
      end
      live.each do |r|
        started = now - r[:decode_ms].to_f / 1000
        spread.(generated, r[:generated].to_f, started, now)
        spread.(prefilled, r[:processed].to_f - r[:cached_tokens].to_f, started - r[:prefill_ms].to_f / 1000, started)
      end
      busy, queued, seen = zero.(), zero.(), zero.()
      Usage.levels(snapshots).each do |start, stop, slots, waiting|
        spread.(busy, slots * (stop - start), start, stop)
        spread.(queued, waiting * (stop - start), start, stop)
        spread.(seen, stop - start, start, stop)
      end
      # Of the last bucket only a part has passed.
      passed = Array.new(BUCKETS) { |i| [[now - (from + i * width), width].min, 1e-3].max }
      mean = ->(sums) { sums.zip(seen).map { |sum, s| s.positive? ? (sum / s).round(2) : nil } }
      {start: from.round(3), seconds: width.round(3), now: now.round(3),
       requests: finished.map(&:to_i),
       generated_per_second: generated.zip(passed).map { |n, s| (n / s).round(1) },
       prefill_per_second: prefilled.zip(passed).map { |n, s| (n / s).round(1) },
       cache_hit_rate: prompt.zip(cached).map { |p, c| p.positive? ? (c / p).round(4) : nil },
       busy_slots: mean.(busy), queued: mean.(queued)}
    end
  end
end
