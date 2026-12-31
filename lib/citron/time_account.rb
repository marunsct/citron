module Citron
  # What a GPU thread did for requests since it started, in milliseconds:
  # reading prompts, generating, and everything else a request needs before
  # its prompt can be read (setup), with moves and writes to disk.
  # SlotScheduler keeps one. A request that waits compares two readings to
  # tell what the others did meanwhile, however many they are.
  class GpuTime
    PHASES = %w[setup prefill decode].freeze

    attr_reader :setup, :prefill, :decode

    def initialize = @setup = @prefill = @decode = 0.0

    # phase: an index of PHASES.
    def add(phase, ms)
      case phase
      when 0 then @setup += ms
      when 1 then @prefill += ms
      else @decode += ms
      end
    end
  end

  # Where the time of one request went, from its arrival to its record. Part
  # of Timings.
  #
  # Marks on one monotonic clock cut that time into terms, each from the end
  # of the one before, so that they always add up to the whole:
  #
  #   parse, queue, move and gpu_wait, setup, prefill, decode, tail
  #
  # SlotScheduler says when the request had the GPU (#turn, #rest, #stepped):
  # prefill and decode are then its own time and that of the other requests
  # it waited for, by what those did. This costs a few additions a turn and
  # nothing for each token. docs/observability.md describes every field.
  #
  # Written by the request's own thread until it runs and by the GPU thread
  # from then on; #live is read by others, each field whole.
  module TimeAccount
    SETUP, PREFILL, DECODE = 0, 1, 2
    # A reply that stands still for so many milliseconds has stalled.
    STALL_MS = 250.0
    # Stalls in a record, the longest.
    STALLS = 8

    # The slot it ran in, and host bytes copied to the GPU for its history.
    attr_accessor :slot, :setup_bytes

    def initialize
      @phase = SETUP
      # Time on the GPU by phase. Of the decode phase, what came after the
      # last token stays open until another token proves it to be decoding:
      # else it belongs to the tail.
      @own_setup = @own_prefill = @own_decode = @open_own = 0.0
      # Time others had the GPU while this one could have used it, by what
      # they did; open as above.
      @by_setup = @by_prefill = @by_decode = 0.0
      @open_by_setup = @open_by_prefill = @open_by_decode = 0.0
      @move_ms = @lost_ms = @lost_own_ms = 0.0
      @steps = @rows = 0
      @stalls = nil
    end

    # --- marks, in the order of a request's life; times are in milliseconds
    # of the monotonic clock

    def arrived(at) = @arrived = at
    def enqueued(at) = @enqueued = at
    # It has a slot, after waiting so long.
    def granted(wait_ms) = @granted = (@enqueued ||= clock-wait_ms) + wait_ms

    # Around the wait for another GPU to park the conversation.
    def moving
      @moving = clock
      yield
    ensure
      @move_ms += clock-@moving
      @moving = nil
    end

    # The first token of the answer, or of a tool call: what a client waits
    # for behind the reasoning.
    def answering = @first_content ||= clock

    # A fresh account for a request that lost its GPU and runs again. What
    # the lost run took stays part of its wait in the queue.
    def again
      now = clock
      self.class.new.tap { |fresh| fresh.carry(@arrived, @enqueued, @lost_ms + now - (@granted || now), @lost_own_ms + own_ms) }
    end

    # --- SlotScheduler, on the GPU thread; gpu is its GpuTime

    # The request goes on running.
    def turn(now, gpu)
      @first_turn ? waited(now, gpu) : @first_turn = now
      @gpu, @since = gpu, now
    end

    # It gives up the GPU, or has ended.
    def rest(now)
      charge(now)
      @since = nil
      seen(now, @gpu, 0.0)
    end

    # A step that it shared with rows-1 other requests, before gpu counts it.
    # Every one of them had the whole step.
    def stepped(from, now, rows, gpu)
      waited(from, gpu)
      @open_own += now-from
      @steps += 1
      @rows += rows
      seen(now, gpu, now-from)
    end

    # --- readings

    # The account until now, which ends the request: every field of its
    # record that is about time, those that do not apply left out.
    def account(now = clock)
      ends = [@arrived, @enqueued, @granted, @first_turn, read_from, @decode_start, decoded_until]
      # A mark that was never set: the phase is still open, or it was skipped.
      6.downto(0) { |i| ends[i] ||= ends[i+1] || now }
      parse, queue, wait, setup, prefill, decode, tail = [*ends, now].each_cons(2).map { |from, to| to-from }
      own = [[@own_prefill, prefill].min, [settled(@own_decode, @open_own + (@since ? @last_token.to_f-@since : 0.0)), decode].min] if @first_turn
      stalls = self.stalls
      {duration_ms: now-ends.first,
       parse_ms: parse, queue_ms: queue, lost_ms: (@lost_ms if @lost_ms.positive?), lost_own_ms: (@lost_own_ms if @lost_ms.positive?),
       move_ms: @move_ms, gpu_wait_ms: wait-@move_ms, setup_ms: setup, setup_path: @cache_outcome&.path, setup_bytes: setup_bytes,
       prefill_ms: prefill, prefill_own_ms: own&.first, decode_ms: decode, decode_own_ms: own&.last, tail_ms: tail,
       **(own ? blocked : {}), ttft_ms: (@first_token-ends.first if @first_token), ttfc_ms: (@first_content-ends.first if @first_content),
       stalls: (longest(stalls) if stalls.any?), stall_n: (stalls.size if stalls.any?), stalled_ms: (stalls.sum { |_, ms, _| ms } if stalls.any?),
       slot: slot, rows_mean: (@rows.fdiv(@steps) if @steps.positive?), context_peak: (@cache_n + @prompt_n + @predicted_n if @decode_start)}.compact
    end

    # Every time the reply stood still, longest or not: [milliseconds from its
    # start, how long, what the GPU did most].
    def stalls
      return [] unless @stalls && @predicted_n > 1
      # The last one is no stall if no token came after it.
      @stalls.filter_map { |at, ms, cause| [at-@decode_start, ms, cause] if at < @last_token }
    end

    # Which phase the request is in, since when, and how long others kept it
    # waiting.
    def progress(now = clock)
      phase, since = if @decode_start then ['decode', @decode_start]
                     elsif @start then ['prefill', @start]
                     elsif @first_turn then ['restoring', @first_turn]
                     elsif (moving = @moving) then ['moving', moving]
                     elsif @granted then ['waiting_gpu', @granted + @move_ms]
                     else ['queued', @enqueued || now]
                     end
      {phase: phase, phase_ms: (now-since).round, blocked_ms: (blocked.values.sum + @open_by_setup + @open_by_prefill + @open_by_decode).round}
    end

    protected def carry(arrived, enqueued, lost, lost_own)
      @arrived, @enqueued, @lost_ms, @lost_own_ms = arrived, enqueued, lost, lost_own
    end

    private

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

    # The prompt (or the reply) starts now; what the turn did so far was the
    # phase before. now: the mark that Timings keeps too.
    def enter(phase, now)
      if @since
        charge(now)
        @since = now
      end
      @phase = phase
    end

    # Count the GPU time since @since.
    def charge(now)
      ms = now-@since
      @gpu.add(@phase, ms)
      case @phase
      when SETUP then @own_setup += ms
      when PREFILL then @own_prefill += ms
      else
        if @last_token && @last_token >= @since
          @own_decode += @open_own + @last_token-@since
          @by_setup += @open_by_setup
          @by_prefill += @open_by_prefill
          @by_decode += @open_by_decode
          @open_by_setup = @open_by_prefill = @open_by_decode = 0.0
          @open_own = now-@last_token
        else
          @open_own += ms
        end
      end
    end

    # The GPU's time so far, and more that it does not count yet, so that
    # #waited sees only what comes after.
    def seen(now, gpu, more)
      @rested = now
      @seen_setup, @seen_prefill, @seen_decode = gpu.setup, gpu.prefill, gpu.decode+more
    end

    # Its turn again: others had the GPU since #seen.
    def waited(now, gpu)
      setup, prefill, decode = gpu.setup-@seen_setup, gpu.prefill-@seen_prefill, gpu.decode-@seen_decode
      if @phase == DECODE
        @open_by_setup += setup
        @open_by_prefill += prefill
        @open_by_decode += decode
        stalled(now-@rested, setup, prefill, decode) if now-@rested >= STALL_MS
      else
        @by_setup += setup
        @by_prefill += prefill
        @by_decode += decode
      end
    end

    def stalled(ms, *others)
      most = others.max
      # Neither this request nor another one: the host was busy elsewhere.
      cause = others.sum*2 < ms ? 'other' : GpuTime::PHASES[others.index(most)]
      (@stalls ||= []) << [@rested, ms, cause]
    end

    def longest(stalls) = stalls.max_by(STALLS) { |_, ms, _| ms }.sort_by(&:first)

    # Whether a token came in the turn that is not over yet, so that the open
    # amounts turned out to be decoding.
    def settled? = @since && @phase == DECODE && @last_token && @last_token >= @since
    def settled(sum, open) = settled? ? sum+open : sum

    def blocked
      {blocked_setup_ms: settled(@by_setup, @open_by_setup), blocked_prefill_ms: settled(@by_prefill, @open_by_prefill),
       blocked_decode_ms: settled(@by_decode, @open_by_decode)}
    end

    def own_ms = @own_setup + @own_prefill + @own_decode + @open_own

    # Where reading the prompt began. With nothing to read, what came before
    # the reply was setup.
    def read_from = @prompt_n == 0 && @decode_start ? @decode_start : @start

    # The last token. One token takes no time to decode, as in Timings#to_h.
    def decoded_until = @decode_start && @predicted_n > 1 ? @last_token : @decode_start
  end
end
