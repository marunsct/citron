require_relative 'profile'
require_relative 'prompt_cache'

module Citron
  # One copy of the model on one GPU: its prompt cache (resident slots and
  # parked sessions) and the thread that runs its requests on that GPU.
  # A server with several GPUs keeps one replica per GPU behind one endpoint.
  class Replica
    attr_reader :index, :gpu_index, :cache, :slot_scheduler, :error

    # state: :loading until #load finishes (or :ready when the graphs are
    # recorded lazily by the first request), :failed if loading raised.
    def initialize(index, cache, slot_scheduler, gpu_index: nil, state: :ready)
      @index, @cache, @slot_scheduler, @gpu_index, @state = index, cache, slot_scheduler, gpu_index, state
    end

    def state = @state
    def ready? = @state == :ready
    def failed? = @state == :failed
    def slots = @slot_scheduler.slots
    def label = @gpu_index ? "GPU #{@gpu_index}" : 'GPU'

    # Run a request on this replica's GPU thread (see SlotScheduler#run).
    def run(sampling, ids, work, cancelled: nil, &deliver)
      @slot_scheduler.run(@cache.configuration(sampling, ids), work, prepare: -> { @cache.prepare(sampling, ids) },
                          cancelled: cancelled, &deliver)
    end

    # Load the weights and record the graphs now, on the GPU thread, rather
    # than on the first request. Returns true when the replica is ready.
    def load
      started = Profile.clock
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { nil }, prepare: -> { @cache.load })
      @state = :ready
      warn format('citron %s: ready in %.1f s', label, (Profile.clock-started)/1000)
      true
    rescue StandardError => e
      @state, @error = :failed, e
      warn "citron #{label}: failed to load, serving without it: #{e.message}"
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
      moved = @slot_scheduler.run(@cache.configuration(nil, nil), lambda do |_pause, _out|
        began = Profile.clock
        @cache.move_out(slot, key, size)
      end)
      finished = Profile.clock
      how = moved.is_a?(Integer) ? format(', %d of its tokens\' rows from the background copy', moved) : ''
      warn format('citron %s: %s %d-token conversation for another GPU in %.1f ms after waiting %.1f ms for the GPU%s', label,
                  moved ? 'parked' : 'kept', size, finished-(began || finished), (began || finished)-started, how)
      !!moved
    rescue StandardError => e
      warn "citron #{label}: could not release a conversation: #{e.message}"
      false
    end

    # Write the resident conversations to disk on this replica's GPU thread
    # (PromptCache#persist_residents). Returns how many were written.
    def persist(disk, deadline)
      return 0 unless @cache.respond_to?(:persist_residents)
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { @cache.persist_residents(disk, deadline) }).to_i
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
  # fewest requests in its slots; ties go to the replica listed first, so
  # --gpu should name the GPU on the fastest link first.
  class Router
    # What the router knows of a request: its key, PromptCache.chain of its
    # prompt, and whether it may reuse cached tokens at all.
    Request = Struct.new(:key, :chain, :reuse)
    # move_from: the replica (and slot) to park the conversation from first.
    Plan = Struct.new(:replica, :move_from, :slot, :key, :size)
    MOVE_MARGIN = 2
    MOVE_TOKENS = 65_536

    def initialize(replicas)
      @replicas = replicas
    end

    # free: [[replica index, busy slots], ...] as Scheduler passes them.
    def choose(free, request = nil) = plan(free, request)&.replica

    def plan(free, request = nil)
      busy = free.select { |index, _| @replicas.fetch(index).ready? }.to_h
      return if busy.empty?
      least = busy.min_by { |index, n| [n, index] }.first
      home, resident = home(request) if request&.reuse
      # A home without a free slot cannot hold it idle any more.
      return Plan.new(least) unless home && busy.key?(home)
      return Plan.new(home) if home == least || busy[home] - busy[least] < MOVE_MARGIN + resident.size / MOVE_TOKENS
      Plan.new(least, home, resident.slot, resident.key, resident.size)
    end

    private

    # The replica and slot that hold the request's conversation idle.
    def home(request)
      best = keyed = nil
      @replicas.each_with_index do |replica, index|
        next unless replica.ready?
        replica.residents.each do |r|
          next if r.busy || r.size.zero?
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
