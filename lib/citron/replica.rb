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
  class Replica
    # Failures in a row that take a GPU out of service.
    FAIL_AFTER = 3

    # The graphs could not be recorded (or the weights loaded) for a request.
    class PrepareFailed < EngineError; end

    attr_reader :index, :gpu_index, :cache, :slot_scheduler, :error, :failures
    # Called with the replica, on any thread, when a failure took it out of
    # service.
    attr_writer :on_failed

    # state: :loading until #load finishes (or :ready when the graphs are
    # recorded lazily by the first request), :failed if loading raised or
    # the GPU failed since.
    # fail_after: failures in a row that take it out of service, 0 for never.
    def initialize(index, cache, slot_scheduler, gpu_index: nil, state: :ready, fail_after: FAIL_AFTER)
      @index, @cache, @slot_scheduler, @gpu_index, @state = index, cache, slot_scheduler, gpu_index, state
      @fail_after = fail_after
      # Guards the state and the counts below: every request thread and the
      # GPU thread report here. Nothing is called while it is held.
      @lock = Mutex.new
      @failures, @incidents, @streak, @suspect = 0, [], {}, false
      @slot_scheduler.on_death = method(:thread_died) if @slot_scheduler.respond_to?(:on_death=)
    end

    def state = @state
    def ready? = @state == :ready
    def failed? = @state == :failed
    # Whether the last request that says anything about this GPU failed on it.
    def suspect? = @suspect
    # Whether #load may bring it back: not once its GPU thread has ended.
    def retryable? = failed? && !@slot_scheduler.dead?
    def slots = @slot_scheduler.slots
    def label = @gpu_index ? "GPU #{@gpu_index}" : 'GPU'

    # Whether e is a failure of a GPU, which another one, or this one with
    # its graphs recorded again, may not repeat. Compute.check and the native
    # code raise a bare RuntimeError. An ArgumentError and the like is a
    # mistake in the engine that the same request meets anywhere, and an
    # IOError the client's or the disk's.
    def self.fault?(e) = e.instance_of?(RuntimeError) || e.is_a?(EngineError)

    # Run a request on this replica's GPU thread (see SlotScheduler#run).
    def run(sampling, ids, work, cancelled: nil, &deliver)
      # What the caller's block raises says nothing about the GPU.
      talking = false
      tell = lambda do |*args|
        talking = true
        deliver.call(*args)
        talking = false
      end
      value = @slot_scheduler.run(@cache.configuration(sampling, ids), work, prepare: -> { prepare(sampling, ids) },
                                  cancelled: cancelled, &tell)
      worked
      value
    rescue RequestError
      # Found in the finished reply (guided_output_failed): the GPU did its part.
      worked
      raise
    rescue StandardError => e
      failure(e, ids.hash) if !talking && Replica.fault?(e)
      raise
    end

    # Load the weights and record the graphs now, on the GPU thread, rather
    # than on the first request. Returns true when the replica is ready. A
    # failed replica stays failed until this succeeds.
    def load
      started = Profile.clock
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { nil }, prepare: -> { @cache.load }, slotless: true)
      @lock.synchronize do
        @streak.clear
        @suspect = false
        @state, @error = :ready, nil
      end
      warn format('citron %s: ready in %.1f s', label, (Profile.clock-started)/1000)
      true
    rescue StandardError => e
      before = @lock.synchronize { @error.tap { @state, @error = :failed, e } }
      # Once for each cause: a GPU that stays away is tried again for days.
      warn "citron #{label}: failed to load, serving without it: #{e.message}" unless before&.message == e.message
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

    def to_h = {gpu: @gpu_index, state: @state, slots: slots}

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
      raise PromptCache::Stale, "#{label} was taken out of service" if failed?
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
        @suspect = true
        # A request that fails wherever it runs, and is sent again and again,
        # counts once, or it would take one GPU after the other out. Recording
        # the graphs has nothing to do with the request.
        @streak[error.is_a?(PrepareFailed) || prompt.nil? ? error.object_id : prompt] = true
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

  # Picks the replica for the request at the head of the queue, among the
  # ready replicas with a free slot.
  #
  # A conversation that sits idle in a replica's slot stays there (its
  # "home"): it continues without prefilling. Conversations are found by
  # prompt_cache_key, or without one by the longest shared prefix, as
  # PromptCache picks slots. The home loses only when it runs clearly more
  # requests than the least busy replica (MOVE_MARGIN, more for longer
  # conversations, which cost more to move); the conversation then moves
  # through the shared store. Everything else goes to the replica with the
  # fewest requests in its slots; ties go to a replica whose last request did
  # not fail, then to the one listed first, so --gpu should name the GPU on
  # the fastest link first.
  class Router
    # What the router knows of a request: its key, PromptCache.chain of its
    # prompt, whether it may reuse cached tokens at all, and how many passes
    # it runs through the looped layers (nil for one).
    Request = Struct.new(:key, :chain, :reuse, :loops) do
      def looped? = !loops.nil? && loops > 1
    end
    # move_from: the replica to park the conversation from first. slot, key and
    # size: the conversation, in move_from or in replica itself, if it is home.
    Plan = Struct.new(:replica, :move_from, :slot, :key, :size) do
      def home = slot && [move_from || replica, slot]
    end
    MOVE_MARGIN = 2
    MOVE_TOKENS = 65_536

    def initialize(replicas)
      @replicas = replicas
      @loop_lock = Mutex.new
      @places = []
      @claims = []
    end

    # A request that is sent to a conversation's slot (or moves it away)
    # claims it: until the request has taken the slot, the replica still
    # reports it idle, and a second request of the conversation would be sent
    # after the first to a slot it cannot have. #release_home once the
    # replica reports the slot busy, or the request has ended.
    def claim_home(plan) = @loop_lock.synchronize { @claims << plan if plan.home }
    def release_home(plan) = @loop_lock.synchronize { @claims.delete_if { |other| other.equal?(plan) } }

    # Each replica runs one looped request at a time. A request takes a place
    # before it queues (nil when none is left, so that the caller can refuse
    # it at once), says when it starts to wait and which replica it got, and
    # gives the place back. One that never starts, because its response was
    # dropped, loses the place after CLAIM_TIMEOUT seconds, somewhat later
    # than its place in line (Scheduler's claim_timeout).
    Place = Struct.new(:at, :started, :replica)
    CLAIM_TIMEOUT = 15

    def admit_loop
      @loop_lock.synchronize do
        now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        @places.reject! { |place| !place.started && now - place.at > CLAIM_TIMEOUT }
        next if @places.size >= loop_slots
        @places << (place = Place.new(now, false, nil))
        place
      end
    end

    def start_loop(place) = @loop_lock.synchronize { place.started = true }
    def begin_loop(place, index) = @loop_lock.synchronize { place.replica = index }
    # Done with that replica, before its slot is free: a request that waits
    # for either looks only once.
    def leave_loop(place) = @loop_lock.synchronize { place.replica = nil }
    def end_loop(place) = @loop_lock.synchronize { @places.delete_if { |other| other.equal?(place) } }

    def loop_slots = @replicas.count { |replica| !replica.failed? }
    # Looped requests that wait or run.
    def looping = @loop_lock.synchronize { @places.size }

    # free: [[replica index, busy slots], ...] as Scheduler passes them.
    def choose(free, request = nil) = plan(free, request)&.replica

    def plan(free, request = nil)
      busy = free.select { |index, _| @replicas.fetch(index).ready? }.to_h
      if request&.looped?
        taken = @loop_lock.synchronize { @places.filter_map(&:replica) }
        busy = busy.except(*taken)
      end
      return if busy.empty?
      # A new looped conversation rather goes where none has to make way.
      least = busy.min_by do |index, n|
        [n, request&.looped? && holds_loop?(index) ? 1 : 0, @replicas.fetch(index).suspect? ? 1 : 0, index]
      end.first
      home, resident = home(request) if request&.reuse
      # A home without a free slot cannot hold it idle any more.
      return Plan.new(least) unless home && busy.key?(home)
      stays = home == least || busy[home] - busy[least] < MOVE_MARGIN + resident.size / MOVE_TOKENS
      Plan.new(*(stays ? [home, nil] : [least, home]), resident.slot, resident.key, resident.size)
    end

    private

    def holds_loop?(index) = @replicas.fetch(index).residents.any? { |r| (r.loops || 1) > 1 && r.size.positive? }

    # The replica and slot that hold the request's conversation idle.
    def home(request)
      best = keyed = nil
      claimed = @loop_lock.synchronize { @claims.map(&:home) }
      @replicas.each_with_index do |replica, index|
        next unless replica.ready?
        replica.residents.each do |r|
          next if r.busy || r.size.zero? || (r.loops || 1) != (request.loops || 1)
          next if claimed.include?([index, r.slot])
          if request.key
            next unless r.key == request.key
            # Agents sharing a key keep a branch each: the longest match wins.
            n = 0
            n += 1 while request.chain && n < r.chain.size && n < request.chain.size && r.chain[n] == request.chain[n]
            keyed = [n, index, r] if !keyed || n > keyed[0]
          elsif r.key.nil? && request.chain
            n = 0
            n += 1 while n < r.chain.size && n < request.chain.size && r.chain[n] == request.chain[n]
            matched = n * PromptCache::CHAIN_BLOCK
            # As PromptCache#select_session: reuse at least half of it.
            best = [matched, index, r] if matched.positive? && matched*2 >= r.size && (!best || matched > best[0])
          end
        end
      end
      return keyed.drop(1) if keyed
      best && best.drop(1)
    end
  end
end
