require 'json'
require_relative 'errors'

module Citron
  # GET /dashboard (a page that polls GET /stats) and the numbers behind
  # it: what runs now, and totals, rates and per-bucket series over a
  # window of the request log (RequestLog).
  module Dashboard
    HTML = File.join(__dir__, 'dashboard.html')
    DEFAULT_MINUTES = 60
    BUCKETS = 60
    RECENT = 100

    def self.html = File.read(HTML)

    # query: minutes (window, default 60, at most the log's retention),
    # recent (rows of finished requests, default 100).
    def self.stats(server, query = {})
      log = server.request_log
      most = (log.retention / 60).floor
      minutes, recent = window(query)
      minutes = [minutes, most].min
      now = Time.now.to_f
      from = now - minutes * 60
      # A request that ended inside the window may have started before it.
      requests = log.records(since: from, type: 'request')
      snapshots = log.records(since: from, type: 'snapshot')
      {now: now.round(3), model: server.model_name, started_at: server.started_at.to_f.round(3),
       retention_hours: log.hours, log_dir: log.dir && File.basename(File.expand_path(log.dir)), logged: log.size,
       minutes: minutes, current: server.snapshot, live: server.live_requests,
       summary: summary(requests, minutes * 60),
       series: series(requests, snapshots, from, now),
       recent: requests.last(recent).reverse}
    end

    # The minutes and recent of a query.
    def self.window(query)
      minutes = query.key?('minutes') ? Float(query['minutes'], exception: false) : DEFAULT_MINUTES
      recent = Integer(query.fetch('recent', RECENT), exception: false)
      raise RequestError, 'minutes and recent must be numbers' unless minutes && recent
      raise RequestError, 'minutes must be positive' unless minutes.positive?
      raise RequestError, 'recent must be nonnegative' if recent.negative?
      [minutes, recent]
    end

    def self.summary(requests, seconds)
      done = requests.select { |r| r['status'] == 'ok' }
      sum = ->(list, field) { list.sum { |r| r[field].to_f } }
      prompt = sum.(done, 'prompt_tokens')
      cached = sum.(done, 'cached_tokens')
      prefill_tokens = sum.(done, 'prefill_tokens')
      prefill_ms = sum.(done, 'prefill_ms')
      decoded = done.select { |r| r['generated_tokens'].to_i > 1 && r['decode_ms'].to_f.positive? }
      drafted = sum.(done, 'draft_n')
      generated = sum.(done, 'generated_tokens')
      {requests: requests.size, ok: done.size,
       statuses: requests.group_by { |r| r['status'] }.transform_values(&:size),
       prompt_tokens: prompt.to_i, cached_tokens: cached.to_i, prefill_tokens: prefill_tokens.to_i,
       cache_hit_rate: prompt.positive? ? (cached / prompt).round(4) : nil,
       full_hits: done.count { |r| r['cache_reason'] == 'hit' },
       prefill_seconds: (prefill_ms / 1000).round(1), decode_seconds: (sum.(done, 'decode_ms') / 1000).round(1),
       prefill_per_second: prefill_ms.positive? ? (1000 * prefill_tokens / prefill_ms).round(1) : nil,
       decode_per_second: percentiles(decoded.map { |r| r['decode_per_second'].to_f }),
       generated_tokens: generated.to_i, reasoning_tokens: sum.(done, 'reasoning_tokens').to_i,
       generated_per_second: (generated / seconds).round(1),
       queue_ms: percentiles(done.map { |r| r['queue_ms'].to_f }),
       first_token_ms: percentiles(done.map { |r| r['queue_ms'].to_f + r['prefill_ms'].to_f }),
       duration_ms: percentiles(done.map { |r| r['duration_ms'].to_f }),
       draft_acceptance: drafted.positive? ? (sum.(done, 'draft_accepted') / drafted).round(3) : nil,
       reasons: done.group_by { |r| r['cache_reason'] || 'unknown' }.transform_values(&:size),
       reason_tokens: done.group_by { |r| r['cache_reason'] || 'unknown' }.transform_values { |l| sum.(l, 'prefill_tokens').to_i },
       paths: done.group_by { |r| r['cache_path'] || 'unknown' }.transform_values(&:size),
       finish_reasons: done.group_by { |r| r['finish_reason'] || 'unknown' }.transform_values(&:size)}
    end

    def self.percentiles(values)
      return nil if values.empty?
      sorted = values.sort
      at = ->(q) { sorted[((sorted.size - 1) * q).round].round(1) }
      {p10: at.(0.1), p50: at.(0.5), p90: at.(0.9), p95: at.(0.95), max: sorted.last.round(1),
       mean: (sorted.sum / sorted.size).round(1), n: sorted.size}
    end

    # BUCKETS equal buckets from `from` to `to`: requests finished, tokens
    # prefilled and generated per second (each request's tokens spread over
    # the time it spent on them, so a long reply is not one spike), the
    # token cache hit rate of the prompts finished, and busy slots and
    # queued requests from the minute snapshots.
    def self.series(requests, snapshots, from, to)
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
        i = ((t - from) / width).floor.clamp(0, BUCKETS - 1)
        finished[i] += 1
        next unless r['status'] == 'ok'
        prompt[i] += r['prompt_tokens'].to_f
        cached[i] += r['cached_tokens'].to_f
        decode_start = t - r['decode_ms'].to_f / 1000
        spread.(generated, r['generated_tokens'].to_f, decode_start, t)
        spread.(prefilled, r['prefill_tokens'].to_f, decode_start - r['prefill_ms'].to_f / 1000, decode_start)
      end
      busy, queued = zero.(), zero.()
      seen = Array.new(BUCKETS, 0)
      snapshots.each do |s|
        i = ((s['t'].to_f - from) / width).floor.clamp(0, BUCKETS - 1)
        busy[i] += s['busy'].to_f
        queued[i] += s['queued'].to_f
        seen[i] += 1
      end
      {start: from.round(3), seconds: width.round(3),
       requests: finished.map(&:to_i),
       generated_per_second: generated.map { |n| (n / width).round(1) },
       prefill_per_second: prefilled.map { |n| (n / width).round(1) },
       cache_hit_rate: prompt.zip(cached).map { |p, c| p.positive? ? (c / p).round(4) : nil },
       busy_slots: busy.zip(seen).map { |b, n| n.positive? ? (b / n).round(2) : nil },
       queued: queued.zip(seen).map { |q, n| n.positive? ? (q / n).round(2) : nil }}
    end
  end
end
