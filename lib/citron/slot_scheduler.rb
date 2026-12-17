require_relative 'prompt_cache'

module Citron
  # Runs requests on one GPU thread, each in its own fiber, so that several
  # resident slots take turns: a request gives up the GPU at its pause points
  # (between 8K prefill chunks and every few decoded tokens) and the next
  # admitted request continues in its own slot.
  #
  # Requests are admitted in arrival order while a slot is free. A request
  # whose sampling configuration needs differently recorded graphs waits
  # until the running ones finish; later arrivals queue behind it.
  class SlotScheduler
    Cancelled = PromptCache::Cancelled
    Job = Struct.new(:work, :configuration, :events, :fiber, :cancelled, :prepare)

    def initialize(slots)
      raise ArgumentError, 'slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?
      @slots = slots
      @mutex = Mutex.new
      @ready = ConditionVariable.new
      @waiting = []
      @active = []
      @closed = false
      @thread = Thread.new { serve }
      @thread.name = 'citron-gpu' if @thread.respond_to?(:name=)
    end

    attr_reader :slots

    # The number of requests that hold a slot.
    def processing = @mutex.synchronize { @active.size }
    def queued = @mutex.synchronize { @waiting.size }

    # Run work.call(pause, out) on the GPU thread. Every out.call(*args) is
    # delivered to the block on the calling thread, so a slow client never
    # stalls the GPU. If the block raises (the client went away), the request
    # is cancelled at its next pause point (or when it finishes) and the
    # error is re-raised here.
    #
    # prepare, when given, runs on the GPU thread before the request's fiber
    # starts: recording graphs needs a deeper stack than a fiber has.
    def run(configuration, work, prepare: nil, &deliver)
      job = Job.new(work, configuration, Queue.new, nil, false, prepare)
      @mutex.synchronize do
        raise IOError, 'scheduler closed' if @closed
        @waiting << job
        @ready.signal
      end
      finished = false
      loop do
        kind, value = job.events.pop
        case kind
        when :emit then deliver.call(*value)
        when :done
          finished = true
          return value
        when :error
          finished = true
          raise value
        end
      end
    rescue Exception
      unless finished
        job.cancelled = true
        @mutex.synchronize { @ready.signal }
        # Wait until the fiber has unwound and released its slot.
        nil until %i[done error].include?(job.events.pop.first)
      end
      raise
    end

    def close
      @mutex.synchronize do
        @closed = true
        (@waiting + @active).each { |job| job.cancelled = true }
        @ready.signal
      end
      @thread.join
    end

    private

    def serve
      while (job = next_job)
        unless job.fiber
          begin
            job.prepare&.call
          rescue Exception => e
            job.events << [:error, e]
            next
          end
          job.fiber = start(job)
        end
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) if PromptCache::TRACE
        result = job.fiber.resume
        if PromptCache::TRACE
          warn format('citron turn %x: %.1f ms, %d waiting', job.object_id, Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)-started, queued)
        end
        if job.fiber.alive?
          @mutex.synchronize { @active << job }
        else
          job.events << result
        end
      end
    end

    # Take the next request in turn, admitting waiting ones into free slots.
    def next_job
      @mutex.synchronize do
        loop do
          admit
          return @active.shift unless @active.empty?
          return nil if @closed
          @ready.wait(@mutex)
        end
      end
    end

    def admit
      @waiting.reject! do |job|
        next false unless job.cancelled
        job.events << [:error, Cancelled.new('request cancelled')]
        true
      end
      # @active omits the request currently on the GPU, which is never the
      # case here: admit runs only between turns.
      while (job = @waiting.first) && @active.size < @slots
        break unless @active.all? { |other| other.configuration == job.configuration }
        @active << @waiting.shift
      end
    end

    def start(job)
      Fiber.new do
        # Output never raises: a request stops only at a pause point, where
        # its slot's device state is whole.
        out = ->(*args) { job.events << [:emit, args] unless job.cancelled }
        pause = lambda do
          raise Cancelled, 'request cancelled' if job.cancelled
          Fiber.yield
          raise Cancelled, 'request cancelled' if job.cancelled
        end
        [:done, job.work.call(pause, out)]
      rescue Exception => e
        [:error, e]
      end
    end
  end
end
