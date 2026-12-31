require 'minitest/autorun'
require_relative '../lib/citron/replica'
require_relative '../lib/citron/router'

# Which GPU a request goes to, over replicas that only say what they hold.
class RouterTest < Minitest::Test
  Resident = Citron::PromptCache::Resident
  Request = Citron::Router::Request
  Plan = Citron::Router::Plan

  Card = Struct.new(:index, :slots, :capacity, :state, :residents, :bad) do
    def ready? = state == :ready
    def draining? = state == :draining
    def in_service? = %i[ready loading].include?(state)
    def suspect? = !!bad
  end

  # shapes: [[slots, tokens], ...].
  def cards(*shapes) = shapes.each_with_index.map { |(slots, capacity), i| Card.new(i, slots, capacity, :ready, [], false) }
  def held(slot, key, size, busy: false, loops: 1, tokens: nil) = Resident.new(slot, key, size, tokens ? Citron::PromptCache.chain(tokens) : [], busy, loops)
  def ask(prompt, need = prompt + Citron::Router::REPLY_ROOM, key: nil, loops: 1) = Request.new(key, nil, true, loops, prompt, need)

  MIXED = [[4, 170_000], [8, 85_000]].freeze

  # How requests were placed when every GPU had to have the same slots, kept
  # as it was.
  class OneShape
    def initialize(replicas) = (@replicas, @places, @claims = replicas, [], [])
    attr_reader :places, :claims

    def plan(free, request = nil)
      busy = free.select { |index, _| @replicas.fetch(index).ready? }.to_h
      busy = busy.except(*@places) if request&.looped?
      return if busy.empty?
      least = busy.min_by do |index, n|
        [n, request&.looped? && holds_loop?(index) ? 1 : 0, @replicas.fetch(index).suspect? ? 1 : 0, index]
      end.first
      home, resident = home(request) if request&.reuse
      return Plan.new(least) unless home && busy.key?(home)
      stays = home == least || busy[home] - busy[least] < 2 + resident.size / 65_536
      Plan.new(*(stays ? [home, nil] : [least, home]), resident.slot, resident.key, resident.size)
    end

    def holds_loop?(index) = @replicas.fetch(index).residents.any? { |r| (r.loops || 1) > 1 && r.size.positive? }

    def home(request)
      best = keyed = nil
      @replicas.each_with_index do |replica, index|
        next unless replica.ready?
        replica.residents.each do |r|
          next if r.busy || r.size.zero? || (r.loops || 1) != (request.loops || 1)
          next if @claims.include?([index, r.slot])
          if request.key
            next unless r.key == request.key
            n = 0
            n += 1 while request.chain && n < r.chain.size && n < request.chain.size && r.chain[n] == request.chain[n]
            keyed = [n, index, r] if !keyed || n > keyed[0]
          elsif r.key.nil? && request.chain
            n = 0
            n += 1 while n < r.chain.size && n < request.chain.size && r.chain[n] == request.chain[n]
            matched = n * 64
            best = [matched, index, r] if matched.positive? && matched*2 >= r.size && (!best || matched > best[0])
          end
        end
      end
      return keyed.drop(1) if keyed
      best && best.drop(1)
    end
  end

  def test_equal_slots_place_every_request_as_before
    seed = (ENV['STRESS_SEED'] || rand(1 << 30)).to_i
    rng = Random.new(seed)
    texts = Array.new(4) { |i| Array.new(640) { |n| i*1000+n } }
    planned = Hash.new(0)
    6000.times do |round|
      slots, tokens = rng.rand(1..8), rng.rand(2) == 1 ? 170_000 : nil
      list = cards(*Array.new(rng.rand(1..3)) { [slots, tokens] })
      list.each do |card|
        card.state = [*[:ready]*8, :loading, :failed].sample(random: rng)
        card.bad = rng.rand(6).zero?
        card.residents = Array.new(slots) do |slot|
          text = texts.sample(random: rng).first(rng.rand(0..640))
          Resident.new(slot, [nil, 'a', 'b'].sample(random: rng), [text.size, rng.rand(200_000)].sample(random: rng), Citron::PromptCache.chain(text),
                       rng.rand(3).zero?, [nil, 1, 3].sample(random: rng))
        end
      end
      router, before = Citron::Router.new(list), OneShape.new(list)
      if rng.rand(3).zero? && list.any?(&:in_service?)
        place = router.admit_loop
        router.begin_loop(place, before.places.push(rng.rand(list.size)).last)
      end
      if rng.rand(3).zero?
        claim = Plan.new(rng.rand(list.size), nil, rng.rand(slots), 'a', 100)
        router.claim_home(claim)
        before.claims << claim.home
      end
      prompt = rng.rand(1..169_000)
      free = list.map { |card| [card.index, rng.rand(2) == 1 ? 0 : slots-1] }.sample(rng.rand(4).zero? ? 1 : list.size, random: rng).sort
      request = Request.new([nil, 'a', 'b', 'c'].sample(random: rng), Citron::PromptCache.chain(texts.sample(random: rng).first(rng.rand(640))),
                            rng.rand(5).positive?, [nil, 1, 3].sample(random: rng), prompt, [prompt+rng.rand(100_000), 170_000].min)
      refute router.picky?(request)
      expected = before.plan(free, request)
      planned[expected.nil? ? :none : expected.move_from ? :move : expected.slot ? :home : :least] += 1
      assert_equal [expected], [router.plan(free, request)], "seed #{seed}, round #{round}"
    end
    # It compared something.
    assert_operator %i[none move home least].map { |kind| planned[kind] }.min, :>, 50, planned.to_s
  end

  def test_a_request_goes_where_a_slot_holds_it
    router = Citron::Router.new(cards(*MIXED))
    everywhere = [[0, 0], [1, 0]]
    # The larger slots are left to those that need them,
    assert_equal 1, router.choose(everywhere, ask(10_000))
    assert_equal 0, router.choose(everywhere, ask(80_000))
    assert_equal 0, router.choose([[0, 3], [1, 0]], ask(120_000, 121_000))
    assert_nil router.choose([[1, 0]], ask(120_000, 121_000))
    # unless their GPU is less busy for its size.
    assert_equal 1, router.choose([[0, 1], [1, 2]], ask(10_000))
    assert_equal 0, router.choose([[0, 1], [1, 3]], ask(10_000))
    assert_equal [false, true, true], [ask(10_000), ask(80_000), ask(85_000, 85_001)].map { |request| router.picky?(request) }
    # A looped conversation fits anywhere, and one that says nothing too.
    assert_equal [1, 1], [ask(10_000, nil, loops: 3), nil].map { |request| router.choose(everywhere, request) }
  end

  def test_a_conversation_leaves_a_slot_it_has_outgrown
    list = cards(*MIXED)
    list[1].residents = [held(2, 'K', 80_000)]
    router = Citron::Router.new(list)
    assert_equal Plan.new(1, nil, 2, 'K', 80_000), router.plan([[0, 0], [1, 5]], ask(60_000, 80_000, key: 'K'))
    # However busy the other one is.
    assert_equal Plan.new(0, 1, 2, 'K', 80_000), router.plan([[0, 3], [1, 0]], ask(84_000, key: 'K'))
    # A home without a free slot has it no more.
    assert_equal Plan.new(0), router.plan([[0, 3]], ask(84_000, key: 'K'))
    assert_nil router.plan([[1, 0]], ask(84_000, key: 'K'))
    # The margin counts requests of the GPU with the fewest slots.
    list[1].residents = [held(2, 'K', 30_000)]
    assert_equal 1, router.plan([[0, 0], [1, 3]], ask(30_000, key: 'K')).replica
    assert_equal [0, 1], router.plan([[0, 0], [1, 4]], ask(30_000, key: 'K')).to_a.first(2)
  end

  def test_the_conversations_of_a_draining_gpu_can_be_fetched
    list = cards([4, 1000], [4, 1000])
    list[0].residents = [held(1, 'K', 700), held(2, 'L', 700, busy: true)]
    list[0].state = :draining
    router = Citron::Router.new(list)
    assert_equal Plan.new(1, 0, 1, 'K', 700), router.plan([[1, 3]], ask(700, 800, key: 'K'))
    assert_equal Plan.new(1), router.plan([[1, 3]], ask(700, 800, key: 'L'))
    list[0].state = :drained
    assert_equal Plan.new(1), router.plan([[1, 3]], ask(700, 800, key: 'K'))
  end

  # Without the GPU for long conversations, those that fit elsewhere get a
  # shorter reply, and the others hear it at once.
  def test_the_slots_in_service_are_what_there_is
    list = cards(*MIXED)
    router = Citron::Router.new(list)
    free = [[1, 0]]
    list[0].state = :loading
    assert_nil router.check(ask(120_000))
    assert_nil router.plan(free, ask(80_000))
    %i[failed draining drained].each do |state|
      list[0].state = state
      assert_equal 1, router.choose(free, ask(80_000))
      error = assert_raises(Citron::Router::NoRoom) { router.check(ask(120_000)) }
      assert_equal 'No GPU in service has slots for a prompt of 120000 tokens', error.message
      assert_raises(Citron::Scheduler::Unavailable) { router.plan(free, ask(85_000, 90_000)) }
    end
    # With none at all the queue says so.
    list[1].state = :failed
    assert_nil router.plan([], ask(120_000))
  end

  def test_another_gpu_must_hold_the_request_too
    list = cards(*MIXED)
    router = Citron::Router.new(list)
    assert_equal [true, true], [0, 1].map { |index| router.other?(index, ask(10_000)) }
    assert_equal [false, true], [0, 1].map { |index| router.other?(index, ask(80_000)) }
    list[0].state = :failed
    assert_equal [true, false], [0, 1].map { |index| router.other?(index, ask(80_000)) }
  end

  def test_looped_requests_may_wait_for_a_place
    list = cards([2, 1000], [2, 1000])
    router = Citron::Router.new(list, loop_queue: 1)
    places = Array.new(3) { router.admit_loop }
    assert places.all?
    assert_nil router.admit_loop
    assert_equal [3, 1], [router.looping, router.loops_queued]
    places.first(2).each_with_index { |place, i| router.start_loop(place); router.begin_loop(place, i) }
    looped = ask(100, nil, loops: 3)
    assert_nil router.choose([[0, 1], [1, 1]], looped)
    router.end_loop(places[1])
    assert_equal 0, router.loops_queued
    assert_equal 1, router.choose([[0, 1], [1, 1]], looped)
    # One that ends its run on a GPU being drained takes nobody's place.
    list[0].state = :draining
    assert router.admit_loop
    assert_nil router.admit_loop
    list[1].state = :failed
    assert_equal [0, nil], [router.loop_slots, router.admit_loop]
  end

  # A long request that waits lets others pass, but the slot it waits for is
  # its own as soon as it is free, however many short ones are in line.
  def test_a_long_request_is_passed_but_not_starved
    list = cards([1, 170_000], [2, 85_000])
    router = Citron::Router.new(list)
    scheduler = Citron::Scheduler.new(slots: [1, 2], depth: 1000, poll: 5)
    done, lock, stop = [], Mutex.new, false
    run = lambda do |request, name, seconds|
      ticket = scheduler.enqueue(passable: router.picky?(request))
      Thread.new do
        ticket.run(choose: ->(free) { router.choose(free, request) }) do |gpu|
          seconds.respond_to?(:pop) ? seconds.pop : sleep(seconds)
          lock.synchronize { done << [name, gpu] }
        end
      end
    end
    gate = Queue.new
    # A short one took the large slot while the others were busier.
    first = Array.new(3) { |i| run.(ask(1000), :first, i == 1 ? gate : 0.05).tap { sleep 0.01 } }
    assert_equal 1, scheduler.active(0)
    long = run.(ask(120_000), :long, 0)
    crowd = Thread.new { threads = []; (threads << run.(ask(1000), :short, 0.002); sleep 0.0005) until stop; threads }
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 5
    sleep 0.01 until lock.synchronize { done.count { |name, _| name == :short } } > 20 || Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
    passed = lock.synchronize { done.dup }
    refute(passed.any? { |name, _| name == :long })
    assert_equal [1], passed.select { |name, _| name == :short }.map(&:last).uniq
    gate << :go
    long.join
    stop = true
    [*first, *crowd.value].each(&:join)
    # Nothing ran there between the one that left and the long one.
    assert_equal %i[first long], done.select { |_, gpu| gpu.zero? }.first(2).map(&:first)
  end
end
