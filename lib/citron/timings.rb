require_relative 'draft_tally'
require_relative 'time_account'

module Citron
  # When a request's prompt and reply were computed, and how much of each: the
  # timings of the API, the dashboard and the request log.
  class Timings
    include TimeAccount

    attr_reader :predicted_n, :cache_n
    # Called with llama.cpp's prompt_progress fields during prefill.
    attr_accessor :on_progress
    # How the prompt cache served this request (CacheStats::Outcome).
    attr_accessor :cache_outcome
    # What the reply turned out to be (Server::Reply), once it is generated.
    attr_accessor :reply

    # The verdicts on this request's drafted tokens.
    def draft_tally = @draft_tally ||= DraftTally.new

    def start_prompt(fresh, cached)
      now = clock
      enter(PREFILL, now)
      @prompt_n, @cache_n = fresh, cached
      @predicted_n = 0
      @processed = cached
      @start = now
      report_progress
    end

    def advance_prompt(n)
      @processed += n
      report_progress
    end

    def finish_prompt
      now = clock
      enter(DECODE, now)
      @processed = @cache_n + @prompt_n
      @decode_start = now
      report_progress
    end

    private def report_progress
      @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                         time_ms: (clock - @start).round)
    end

    def record_token
      @predicted_n += 1
      @last_token = clock
      @first_token ||= @last_token
    end

    # DFlash2 rounds: proposals drafted and accepted. Tokens decoded in
    # steps shared with other requests (batched steps and batch
    # speculation rounds) count separately, as batched.
    def record_draft(rounds, proposed, accepted)
      @draft = (@draft || [0,0,0,0]).zip([rounds,proposed,accepted,0]).map(&:sum)
    end

    def record_batched(n = 1)
      @draft = (@draft || [0,0,0,0]).tap { |d| d[3] += n }
    end

    # Whether the prompt cache has handed over: #to_h works from then on.
    def started? = !!@start
    # Whether the whole prompt was read. Until then #to_h counts what was.
    def prompt_read? = !!@decode_start

    def to_h
      prompt_n = @decode_start ? @prompt_n : @processed - @cache_n
      prompt_ms = prompt_n.positive? ? (@decode_start || clock) - @start : 0.0
      steps = [@predicted_n - 1, 0].max
      decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
      {cache_n: @cache_n, prompt_n: prompt_n, prompt_ms: prompt_ms,
       prompt_per_token_ms: prompt_n.positive? ? prompt_ms / prompt_n : 0.0,
       prompt_per_second: prompt_ms.positive? ? 1000 * prompt_n / prompt_ms : 0.0,
       predicted_n: @predicted_n, predicted_ms: decode_ms,
       predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
       predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0,
       **draft_fields, **(@cache_outcome&.to_h || {})}
    end

    private def draft_fields
      return {} unless @draft
      rounds, proposed, accepted, batched = @draft
      {draft_rounds: rounds, draft_n: proposed, draft_n_accepted: accepted, draft_batched_n: batched}
    end

    # Where a running request is now, for the dashboard: queued, moving,
    # waiting_gpu, restoring, prefill or decode (TimeAccount#progress), with
    # its rates so far. Read from another thread; each field is written whole.
    def live
      now = clock
      where = progress(now)
      return where unless @start
      total = @cache_n + @prompt_n
      unless @decode_start
        done = @processed - @cache_n
        ms = now - @start
        return {**where, phase: 'prefill', prompt_tokens: total, cached_tokens: @cache_n, processed: @processed,
                prefill_ms: ms.round, prefill_per_second: ms.positive? ? (1000.0 * done / ms).round(1) : 0.0}
      end
      prompt_ms = @decode_start - @start
      steps = [@predicted_n - 1, 0].max
      decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
      {**where, phase: 'decode', prompt_tokens: total, cached_tokens: @cache_n, processed: total, prefill_ms: prompt_ms.round,
       prefill_per_second: prompt_ms.positive? && @prompt_n.positive? ? (1000.0 * @prompt_n / prompt_ms).round(1) : 0.0,
       generated: @predicted_n, decode_ms: (now - @decode_start).round,
       decode_per_second: decode_ms.positive? ? (1000.0 * steps / decode_ms).round(1) : 0.0}
    end
  end
end
