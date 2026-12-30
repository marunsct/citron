require_relative 'prompt_cache'
require_relative 'scheduler'

module Citron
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
  #
  # Replicas may differ in their slots. A request then goes only where a slot
  # holds what it needs. A replica with twice the slots counts as half as busy
  # with the same requests, and ties go to the smaller slots, which leaves the
  # larger ones to those that need them. A conversation that has outgrown its
  # home, or whose home is being drained, moves whatever the others run.
  class Router
    # A request needs slots that no GPU in service has.
    class NoRoom < Scheduler::Unavailable; end

    # What the router knows of a request: its key, PromptCache.chain of its
    # prompt, whether it may reuse cached tokens at all, how many passes it
    # runs through the looped layers (nil for one), the tokens of its prompt,
    # and those it needs a slot for (nil: any slot will do).
    Request = Struct.new(:key, :chain, :reuse, :loops, :prompt, :need) do
      def looped? = !loops.nil? && loops > 1
    end
    # move_from: the replica to park the conversation from first. slot, key and
    # size: the conversation, in move_from or in replica itself, if it is home.
    Plan = Struct.new(:replica, :move_from, :slot, :key, :size) do
      def home = slot && [move_from || replica, slot]
    end
    MOVE_MARGIN = 2
    MOVE_TOKENS = 65_536
    # Tokens of reply that a request needs room for if it does not say. Where
    # no slot has them, the reply gets what there is.
    REPLY_ROOM = 16_384

    # loop_queue: looped requests that may wait for a place (#admit_loop).
    def initialize(replicas, loop_queue: 0)
      @replicas, @loop_queue = replicas, loop_queue
      @loop_lock = Mutex.new
      @places = []
      @claims = []
      shapes = replicas.map { |replica| replica.capacity && [replica.slots, replica.capacity] }
      # With one shape every slot will do, and requests are counted as they are.
      @even = shapes.uniq.size <= 1
      @least_slots = shapes.map(&:first).min unless @even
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
    # than its place in line (Scheduler's claim_timeout). There are loop_queue
    # places more than replicas; who holds one of those waits in line.
    Place = Struct.new(:at, :started, :replica)
    CLAIM_TIMEOUT = 15

    def admit_loop
      @loop_lock.synchronize do
        now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        @places.reject! { |place| !place.started && now - place.at > CLAIM_TIMEOUT }
        slots = loop_slots
        # One that still runs on a replica out of service is in nobody's way.
        next if slots.zero? || @places.count { |p| p.replica.nil? || @replicas.fetch(p.replica).in_service? } >= slots + @loop_queue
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

    def loop_slots = @replicas.count(&:in_service?)
    # Looped requests that wait or run.
    def looping = @loop_lock.synchronize { @places.size }
    # Those among them that wait for one of the others to end.
    def loops_queued = [looping - loop_slots, 0].max

    # Whether some replica's slots are too small for the request: it may then
    # have to wait while others start.
    def picky?(request) = !@even && !request.need.nil? && @replicas.any? { |replica| replica.capacity < request.need }

    # Whether a replica other than index can take the request.
    def other?(index, request)
      need = room(request)
      @replicas.each_with_index.any? { |replica, i| i != index && replica.ready? && holds?(i, need) }
    end

    # Raises NoRoom if the slots long enough for the request's prompt are all
    # out of service.
    def check(request) = room(request) && nil

    # free: [[replica index, busy slots], ...] as Scheduler passes them.
    def choose(free, request = nil) = plan(free, request)&.replica

    # The Plan for the request, or nil while it has to wait. Raises NoRoom as
    # #check does.
    def plan(free, request = nil)
      need = room(request)
      busy = free.select { |index, _| @replicas.fetch(index).ready? }.to_h
      if request&.looped?
        taken = @loop_lock.synchronize { @places.filter_map(&:replica) }
        busy = busy.except(*taken)
      end
      open = busy.keys
      unless @even
        busy = busy.select { |index, _| holds?(index, need) }
        # In requests on the replica with the fewest slots.
        busy = busy.to_h { |index, n| [index, n*@least_slots.fdiv(@replicas.fetch(index).slots)] }
      end
      return if busy.empty?
      # A new looped conversation rather goes where none has to make way.
      least = busy.min_by do |index, n|
        [n, request&.looped? && holds_loop?(index) ? 1 : 0, @replicas.fetch(index).suspect? ? 1 : 0, @even ? 0 : @replicas.fetch(index).capacity, index]
      end.first
      home, resident = home(request) if request&.reuse
      return Plan.new(least) unless home
      if busy.key?(home)
        stays = home == least || busy[home] - busy[least] < MOVE_MARGIN + resident.size / MOVE_TOKENS
      # A home without a free slot cannot hold it idle any more.
      elsif !open.include?(home) && !@replicas.fetch(home).draining?
        return Plan.new(least)
      end
      Plan.new(*(stays ? [home, nil] : [least, home]), resident.slot, resident.key, resident.size)
    end

    private

    # The tokens that a slot must hold for the request: what it needs, or as
    # much as the slots in service have. nil if any slot will do.
    def room(request)
      return if @even || request&.need.nil?
      most = @replicas.filter_map { |replica| replica.capacity if replica.in_service? }.max or return
      raise NoRoom, "No GPU in service has slots for a prompt of #{request.prompt} tokens" if request.prompt >= most
      [request.need, most].min
    end

    def holds?(index, need) = need.nil? || @replicas.fetch(index).capacity >= need

    def holds_loop?(index) = @replicas.fetch(index).residents.any? { |r| (r.loops || 1) > 1 && r.size.positive? }

    # The replica and slot that hold the request's conversation idle. One that
    # is being drained counts: its conversations can still be fetched.
    def home(request)
      best = keyed = nil
      claimed = @loop_lock.synchronize { @claims.map(&:home) }
      @replicas.each_with_index do |replica, index|
        next unless replica.ready? || replica.draining?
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
