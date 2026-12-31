require_relative 'errors'
require_relative 'profile'
require_relative 'prompt_cache'

module Citron
  # One copy of the model on one GPU: its prompt cache (resident slots and
  # parked sessions) and the thread that runs its requests on that GPU.
  # A server with several GPUs keeps one replica per GPU behind one endpoint.
  #
  # It counts the failures of its GPU. One is an incident: the graphs are
  # recorded again and the next request works. fail_after of them with no
  # request that succeeded in between mean a GPU that is lost, or has no room
  # for the model any more, and take the replica out of service (:failed)
  # until #load succeeds again.
  #
  # Somebody may also want the GPU for something else. #drain keeps new
  # requests away (:draining), #unload then moves the conversations to the
  # shared store and frees the GPU's memory (:drained), and #resume with
  # #load brings it back.
  class Replica
    # Failures in a row that take a GPU out of service.
    FAIL_AFTER = 3
    # Prompts remembered that failed on two GPUs (#absolve).
    ABSOLVED = 64

    # The graphs could not be recorded (or the weights loaded) for a request.
    class PrepareFailed < EngineError; end

    attr_reader :index, :gpu_index, :cache, :slot_scheduler, :capacity, :error, :failures
    # Called with the replica, on any thread, when a failure took it out of
    # service.
    attr_writer :on_failed

    # state: :loading until #load finishes (or :ready when the graphs are
    # recorded lazily by the first request), :failed if loading raised or
    # the GPU failed since, :draining and :drained as above.
    # capacity: the tokens that a slot holds, nil if nobody needs to know.
    # fail_after: failures in a row that take it out of service, 0 for never.
    def initialize(index, cache, slot_scheduler, gpu_index: nil, state: :ready, fail_after: FAIL_AFTER, capacity: nil)
      @index, @cache, @slot_scheduler, @gpu_index, @state = index, cache, slot_scheduler, gpu_index, state
      @fail_after, @capacity = fail_after, capacity
      # Guards the state and the counts below: every request thread and the
      # GPU thread report here. Nothing is called while it is held.
      @lock = Mutex.new
      @failures, @incidents, @streak, @suspect, @absolved = 0, [], {}, false, {}
      @slot_scheduler.on_death = method(:thread_died) if @slot_scheduler.respond_to?(:on_death=)
      @slot_scheduler.on_idle_error = ->(e) { failure(e) if Replica.fault?(e) } if @slot_scheduler.respond_to?(:on_idle_error=)
    end

    def state = @state
    def ready? = @state == :ready
    def failed? = @state == :failed
    def draining? = @state == :draining
    def drained? = @state == :drained
    # Whether it takes requests, or will once it has loaded.
    def in_service? = %i[ready loading].include?(@state)
    # Whether the last request that says anything about this GPU failed on it.
    def suspect? = @suspect
    # Whether #load may bring it back: not once its GPU thread has ended.
    def retryable? = failed? && !@slot_scheduler.dead?
    def slots = @slot_scheduler.slots
    def label = @gpu_index ? "GPU #{@gpu_index}" : 'GPU'

    # Whether e is a failure of a GPU, which another one, or this one with
    # its graphs recorded again, may not repeat: a GpuError, graphs that could
    # not be recorded, or a GPU thread that ended. Anything else that comes out
    # of the engine, a RuntimeError or an ArgumentError, is a mistake in it that
    # the same request meets anywhere, and an IOError the client's or the disk's.
    def self.fault?(e) = e.is_a?(EngineError)

    # Run a request on this replica's GPU thread (see SlotScheduler#run).
    # meter: its Timings. failed_on: the replica on which this request met a
    # GpuError before, if it did.
    def run(sampling, ids, work, cancelled: nil, meter: nil, failed_on: nil, &deliver)
      # What the caller's block raises says nothing about the GPU.
      talking = false
      tell = lambda do |*args|
        talking = true
        deliver.call(*args)
        talking = false
      end
      value = @slot_scheduler.run(@cache.configuration(sampling, ids), work, prepare: -> { prepare(sampling, ids) },
                                  cancelled: cancelled, meter: meter, &tell)
      worked
      value
    rescue RequestError
      # Found in the finished reply (guided_output_failed): the GPU did its part.
      worked
      raise
    rescue StandardError => e
      if !talking && Replica.fault?(e)
        prompt = ids.hash
        # Two GPUs failed on it: more likely its fault than theirs.
        [self, failed_on].each { |replica| replica.absolve(prompt) } if e.is_a?(GpuError) && failed_on && !failed_on.equal?(self)
        failure(e, prompt)
      end
      raise
    end

    # Failures on this prompt, past or to come, say nothing about this GPU.
    def absolve(prompt)
      @lock.synchronize do
        @absolved.delete(prompt)
        @absolved[prompt] = true
        @absolved.shift if @absolved.size > ABSOLVED
        @streak.delete(prompt)
        @suspect = false if @streak.empty?
      end
    end

    # Load the weights and record the graphs now, on the GPU thread, rather
    # than on the first request. Returns true when the replica is ready. A
    # failed replica stays failed until this succeeds, and one that is or was
    # being drained, also while this loads, stays out until #resume.
    def load
      return false if draining? || drained?
      started = Profile.clock
      # A drain may come before the GPU thread gets to this (see #unload).
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { nil }, prepare: -> { @cache.load unless draining? || drained? }, slotless: true)
      @lock.synchronize do
        @streak.clear
        @suspect = false
        return false if draining? || drained?
        @state, @error = :ready, nil
      end
      warn format('citron %s: ready in %.1f s', label, (Profile.clock-started)/1000)
      true
    rescue StandardError => e
      before = @lock.synchronize do
        return false if draining? || drained?
        @error.tap { @state, @error = :failed, e }
      end
      # Once for each cause: a GPU that stays away is tried again for days.
      warn "citron #{label}: failed to load, serving without it: #{e.message}" unless before&.message == e.message
      false
    end

    # Take no more requests. Those that hold a slot run to their end; then it
    # is time for #unload. False if its GPU thread has ended: what that holds
    # is only freed with the process.
    def drain
      @lock.synchronize do
        next false if @slot_scheduler.dead?
        @state, @error = :draining, nil unless drained?
        true
      end
    end

    # Undo #drain, wherever it is, or try a failed GPU again: it waits for
    # #load, which has nothing to do if #unload had not begun. False if its
    # GPU thread has ended.
    def resume
      @lock.synchronize do
        next false if @slot_scheduler.dead?
        @state, @error = :loading, nil unless ready?
        true
      end
    end

    # Once no request runs here: park the conversations in the shared store
    # and give the GPU's memory back, unless #resume came first. The GPU
    # thread runs this and #load one after the other, and it looks at the state
    # there, so neither undoes what the other is about to rely on.
    def unload
      started = Profile.clock
      work = ->(_pause, _out) { @cache.respond_to?(:unload) ? @cache.unload : [0, 0] if draining? }
      parked, lost = @slot_scheduler.run(@cache.configuration(nil, nil), work, slotless: true)
      return false unless parked
      warn format('citron %s: drained: %d conversations parked%s, and its memory freed, in %.1f s', label, parked,
                  lost.positive? ? ", #{lost} dropped for want of room" : '', (Profile.clock-started)/1000)
      @lock.synchronize { @state = :drained if draining? }
      true
    rescue StandardError => e
      warn "citron #{label}: could not keep its conversations: #{e.message}"
      # PromptCache#unload frees the memory all the same.
      @lock.synchronize { @state = :drained if draining? }
      false
    end

    # Conversations resident in this replica's slots (PromptCache::Resident).
    def residents = @cache.respond_to?(:residents) ? @cache.residents : []

    # Park the idle conversation in slot into the shared store, on this
    # replica's GPU thread, so that another replica can resume it. Returns
    # whether it moved; on false the other replica prefills it instead.
    def release(slot, key, size)
      started = Profile.clock
      began = nil
      work = lambda do |_pause, _out|
        began = Profile.clock
        @cache.move_out(slot, key, size)
      end
      # Without a slot: requests may have filled them since the move was
      # planned, and this one must not wait for one of them to end.
      moved = @slot_scheduler.run(@cache.configuration(nil, nil), work, slotless: true)
      finished = Profile.clock
      how = moved.is_a?(Integer) ? format(', %d of its tokens\' rows from the background copy', moved) : ''
      warn format('citron %s: %s %d-token conversation for another GPU in %.1f ms after waiting %.1f ms for the GPU%s', label,
                  moved ? 'parked' : 'kept', size, finished-(began || finished), (began || finished)-started, how)
      !!moved
    rescue StandardError => e
      failure(e) if Replica.fault?(e)
      warn "citron #{label}: could not release a conversation: #{e.message}"
      false
    end

    # Write the resident conversations to disk on this replica's GPU thread
    # (PromptCache#persist_residents). Returns how many were written.
    def persist(disk, deadline)
      return 0 unless @cache.respond_to?(:persist_residents)
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { @cache.persist_residents(disk, deadline) }, slotless: true).to_i
    rescue StandardError => e
      warn "citron #{label}: could not write its conversations to disk: #{e.message}"
      0
    end

    def to_h = {gpu: @gpu_index, state: @state, slots: slots, **(@capacity ? {n_ctx: @capacity} : {})}

    # Stop every request on this GPU at its next pause point (shutdown).
    def cancel_all = @slot_scheduler.cancel_all

    def close
      @slot_scheduler.close
      @cache.close
    rescue StandardError => e
      # What a dead GPU thread left behind may not come apart cleanly.
      raise unless @slot_scheduler.dead?
      warn "citron #{label}: could not free the GPU: #{e.message}"
    end

    private

    # A request ran to its end: whatever failed before is over.
    def worked
      @lock.synchronize do
        @streak.clear
        @suspect = false
      end
    end

    # On the GPU thread, before a request starts.
    def prepare(sampling, ids)
      # It was sent here before the replica failed: another may run it, and
      # trying to load the model again is #load's part.
      raise PromptCache::Stale, "#{label} was taken out of service" if failed? || drained?
      @cache.prepare(sampling, ids)
    rescue PromptCache::Cancelled, PromptCache::Stale
      raise
    rescue StandardError => e
      raise PrepareFailed, e.message
    end

    # Count a failure of the GPU. prompt: identifies the request it met.
    def failure(error, prompt = nil)
      out = @lock.synchronize do
        # The requests of one batched step all raise the error it failed with.
        next if @incidents.any? { |seen| seen.equal?(error) }
        @incidents = [*@incidents, error].last(8)
        @failures += 1
        # The graphs are recorded without regard to the prompt.
        prompt = nil if error.is_a?(PrepareFailed)
        next if @absolved.key?(prompt)
        @suspect = true
        # A request that fails wherever it runs, and is sent again and again,
        # counts once, or it would take one GPU after the other out.
        @streak[prompt || error.object_id] = true
        next unless @state == :ready && @fail_after.positive? && @streak.size >= @fail_after
        @state, @error = :failed, error
        @streak.size
      end
      return unless out
      warn "citron #{label}: OUT OF SERVICE after #{out} failures in a row, the last one: #{error.message}"
      @on_failed&.call(self)
    end

    # From the GPU thread, which is about to end.
    def thread_died(error)
      @lock.synchronize do
        @failures += 1
        @state, @error = :failed, error
      end
      warn "citron #{label}: OUT OF SERVICE until the server restarts: its thread stopped"
      @on_failed&.call(self)
    end
  end
end
