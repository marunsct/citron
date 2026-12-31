require_relative 'errors'
require_relative 'prompt_cache'
require_relative 'profile'
require_relative 'time_account'

module Citron
  # Runs requests on one GPU thread, each in its own fiber, so that several
  # resident slots take turns: a request gives up the GPU at its pause points
  # (between 8K prefill chunks and every few decoded tokens) and the next
  # admitted request continues in its own slot.
  #
  # Requests are admitted in arrival order while a slot is free. A request
  # whose sampling configuration needs differently recorded graphs waits
  # until the running ones finish; later arrivals queue behind it.
  #
  # A request may also pause with a step: an object whose #call runs the
  # work that every request paused with it is waiting for (one batched
  # decode step for all of them). When such a request comes up, the step
  # runs once and every request waiting on it resumes in turn. They keep
  # the GPU for quantum steps in a row; then the other requests get a turn.
  #
  # Short maintenance work (moving a conversation out, writing them to disk)
  # takes no slot and runs at the next turn, however many requests run.
  #
  # A request's failure ends that request. If the thread itself fails, every
  # request here gets an EngineError, now and from then on (#dead?).
  class SlotScheduler
    Cancelled = PromptCache::Cancelled
    Job = Struct.new(:work, :configuration, :events, :fiber, :cancelled, :prepare, :step, :slotless, :meter)
    # Seconds between a waiting request's cancellation checks.
    POLL = 0.25

    # idle, when given, is called on the GPU thread while no request is
    # admitted or waiting, again as long as it returns true: short pieces of
    # background work (PromptCache#sync_step), so that a request arriving
    # meanwhile waits for one piece at most.
    def initialize(slots, quantum: 32, name: 'citron-gpu', idle: nil)
      raise ArgumentError, 'slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?
      raise ArgumentError, 'quantum must be a positive integer' unless quantum.is_a?(Integer) && quantum.positive?
      @slots = slots
      @quantum = quantum
      @rounds = 0
      @mutex = Mutex.new
      @ready = ConditionVariable.new
      @waiting = []
      @active = []
      # Every request between #run and its end, the one on the GPU included.
      @jobs = []
      @closed = false
      # What ended the GPU thread, once something has.
      @dead = nil
      @idle = idle
      @idle_done = false
      # What this thread did, for the requests that waited meanwhile.
      @gpu = GpuTime.new
      @name = name
      @thread = Thread.new { serve }
      @thread.name = name if @thread.respond_to?(:name=)
    end

    # name: its thread's.
    attr_reader :slots, :name
    # Called on the GPU thread with the error that ended it, before its
    # requests learn of it.
    attr_writer :on_death
    # Called on the GPU thread with an error that ended background work.
    attr_writer :on_idle_error

    def dead? = !!@dead

    # The number of requests that hold a slot.
    def processing = @mutex.synchronize { holding }
    def queued = @mutex.synchronize { @waiting.size }

    # Run work.call(pause, out) on the GPU thread. pause.call gives up the
    # GPU; pause.call(step) waits for step.call (see above). Every out.call(*args) is
    # delivered to the block on the calling thread, so a slow client never
    # stalls the GPU. If the block raises (the client went away), the request
    # is cancelled at its next pause point (or when it finishes) and the
    # error is re-raised here.
    #
    # prepare, when given, runs on the GPU thread before the request's fiber
    # starts: recording graphs needs a deeper stack than a fiber has.
    # cancelled, when given, is polled on the calling thread: once true (the
    # client went away without any output to fail on), the request is
    # cancelled as above.
    # slotless: maintenance that needs no slot of its own, and no pause.
    # meter: the request's TimeAccount, to learn when it has the GPU.
    def run(configuration, work, prepare: nil, cancelled: nil, slotless: false, meter: nil, &deliver)
      job = Job.new(work, configuration, Queue.new, nil, false, prepare, nil, slotless, meter)
      sent = false
      @mutex.synchronize do
        raise IOError, 'scheduler closed' if @closed
        raise stopped if @dead
        sent = true
        @waiting << job
        @jobs << job
        @ready.signal
      end
      finished = false
      checked = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      loop do
        if cancelled && (now = Process.clock_gettime(Process::CLOCK_MONOTONIC)) - checked >= POLL
          checked = now
          raise Cancelled, 'request cancelled' if cancelled.call
        end
        kind, value = job.events.pop(timeout: POLL)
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
      if sent && !finished
        job.cancelled = true
        @mutex.synchronize { @ready.signal }
        # Wait until the fiber has unwound and released its slot.
        nil until %i[done error].include?(job.events.pop.first)
      end
      raise
    ensure
      @mutex.synchronize { @jobs.delete(job) }
    end

    # Cancel every request, the one on the GPU too: each stops at its next
    # pause point, where its slot's device state is whole, and its #run
    # raises Cancelled. The scheduler stays open for later work.
    def cancel_all
      @mutex.synchronize do
        @jobs.each { |job| job.cancelled = true }
        @ready.signal
        @jobs.size
      end
    end

    def close
      @mutex.synchronize do
        @closed = true
        @jobs.each { |job| job.cancelled = true }
        @ready.signal
      end
      @thread.join
    end

    private

    def serve
      while (job = next_job)
        if job == :idle
          run_idle
          next
        end
        @idle_done = false
        if job.step
          run_step(job)
          next
        end
        unless job.fiber
          begin
            started = clock
            Profile.time('prepare') { job.prepare&.call }
            @gpu.add(TimeAccount::SETUP, clock-started)
          rescue Exception => e
            job.events << [:error, e]
            next
          end
          job.fiber = start(job)
        end
        Profile.time('turn') { resume(job) }
      end
    rescue Exception => e
      die(e)
      raise if e.is_a?(SystemExit) || e.is_a?(Interrupt)
    end

    # Nothing will run here any more, and the state of the GPU is unknown.
    # Every request in #run waits for an event that only this thread sends.
    def die(error)
      jobs = @mutex.synchronize do
        @dead = error
        @waiting.clear
        @active.clear
        @jobs.dup
      end
      warn "citron: the GPU thread #{Thread.current.name} stopped: #{error.full_message}"
      @on_death&.call(error)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
    ensure
      jobs&.each { |job| job.events << [:error, stopped] }
    end

    def clock = Profile.clock

    # One for each request: raising an error writes its backtrace.
    def stopped = EngineError.new("the GPU thread stopped (#{@dead.class}: #{@dead.message})")

    # Requests in @active that hold a slot.
    def holding = @active.count { |job| !job.slotless }

    # Resume a request for one turn, then queue it again (at the front when
    # it waits for a step that shares the GPU) or report how it ended.
    def resume(job, front: false)
      started = clock
      job.meter&.turn(started, @gpu)
      result = job.fiber.resume
      ended = clock
      # Before anyone learns that the request has ended.
      job.meter ? job.meter.rest(ended) : @gpu.add(TimeAccount::SETUP, ended-started)
      warn format('citron turn %x: %.1f ms, %d waiting', job.object_id, ended-started, queued) if PromptCache::TRACE
      if job.fiber.alive?
        job.step = result
        @mutex.synchronize { front && job.step ? @active.unshift(job) : @active << job }
      else
        job.events << result
      end
    end

    # Run job's step once for every request that waits on it, then resume
    # each of them. They stay ahead of the other requests for quantum
    # rounds; the rounds count only while another request is waiting.
    def run_step(job)
      step = job.step
      group = @mutex.synchronize do
        others = @active.select { |other| other.step.equal?(step) }
        @active -= others
        [job, *others]
      end
      started = clock
      Profile.time('step') { step.call }
      ended = clock
      group.each { |member| member.meter&.stepped(started, ended, group.size, @gpu) }
      @gpu.add(TimeAccount::DECODE, ended-started)
      warn format('citron step: %d rows, %.1f ms', group.size, ended-started) if PromptCache::TRACE
      group.each { |member| member.step = nil }
      others, newcomer = @mutex.synchronize do
        # Admit now, ahead of the group, rather than behind it in next_job.
        admit(@slots - group.size)
        [!@active.empty?, @active.any? { |other| !other.fiber }]
      end
      @rounds = others ? @rounds + 1 : 0
      # A request that has not started yet runs its first turn before the
      # next step, so that it joins the batch as soon as it can instead of
      # trailing it by a quantum (and later stepping alone).
      front = !newcomer && @rounds < @quantum
      @rounds = 0 unless front
      # Resume in reverse so that unshift keeps the group's order.
      Profile.time('step resumes') { group.reverse_each { |member| resume(member, front: front) } }
    end

    # Take the next request in turn, admitting waiting ones into free slots.
    def next_job
      @mutex.synchronize do
        loop do
          admit
          return @active.shift unless @active.empty?
          return nil if @closed
          return :idle if @idle && !@idle_done && @waiting.empty?
          Profile.report if @waiting.empty?
          @ready.wait(@mutex)
        end
      end
    end

    def run_idle
      @idle_done = !@idle.call
    rescue StandardError => e
      warn "citron background work failed: #{e.message}"
      @idle_done = true
      @on_idle_error&.call(e)
    end

    # slots: how many slots @active may fill; run_step passes fewer while
    # the group it is stepping is out of @active.
    def admit(slots = @slots)
      @waiting.reject! do |job|
        next false unless job.cancelled
        job.events << [:error, Cancelled.new('request cancelled')]
        true
      end
      # @active omits the request currently on the GPU, which is never the
      # case here: admit runs only between turns.
      maintenance = @waiting.select { |job| job.slotless && fits?(job) }
      unless maintenance.empty?
        @waiting -= maintenance
        @active.unshift(*maintenance)
      end
      while (job = @waiting.first) && holding < slots
        break unless fits?(job)
        @active << @waiting.shift
      end
    end

    def fits?(job) = @active.all? { |other| other.configuration == job.configuration }

    def start(job)
      Fiber.new do
        # Output never raises: a request stops only at a pause point, where
        # its slot's device state is whole.
        out = ->(*args) { job.events << [:emit, args] unless job.cancelled }
        pause = lambda do |step = nil|
          raise Cancelled, 'request cancelled' if job.cancelled
          Fiber.yield(step)
          raise Cancelled, 'request cancelled' if job.cancelled
        end
        [:done, job.work.call(pause, out)]
      rescue Exception => e
        [:error, e]
      end
    end
  end
end
