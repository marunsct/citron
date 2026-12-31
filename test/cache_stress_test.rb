require 'minitest/autorun'
require_relative 'support/fake_gpu'

# Many conversations at once over a small cache, in a random order that
# STRESS_SEED fixes and STRESS_ROUNDS lengthens: some go on, some are
# rewritten, share an opening or are cancelled, plain ones and looped ones.
# Clients pin some openings and release some keys.
# The stand-in GPU raises where rows or states go to the wrong conversation.
class CacheStressTest < Minitest::Test
  include FakeGpu

  SEED = Integer(ENV.fetch('STRESS_SEED', 1))
  ROUNDS = Integer(ENV.fetch('STRESS_ROUNDS', 150))
  Request = Struct.new(:ids, :loops, :fiber, :out, :cancel, :error)

  # What a prompt is answered with, whatever the cache holds.
  def answer(ids, n, loops)
    ids = ids.dup
    Array.new(n) { ids << FakeGpu::Target.next_token(ids, loops); ids.last }
  end

  def prompt(random)
    history = @histories.values.sample(random: random)
    case random.rand(10)
    when 0..4 then history + text(random.rand(1..1500))
    when 5..6 then history.first(random.rand(1..history.size)) + text(random.rand(1..3000))
    else @openings.sample(random: random).then { |ids| ids.first(random.rand(ids.size/2..ids.size)) } + text(random.rand(1..4000))
    end.first(38_000)
  end

  def start(cache, random)
    ids = prompt(random)
    loops = @requests.none? { |other| other.loops > 1 } && random.rand(4).zero? ? 3 : 1
    key = random.rand(6).zero? ? nil : "k#{random.rand(12)}"
    @histories[key] = ids
    request = Request.new(ids, loops, nil, [], random.rand(6).zero? ? random.rand(1..6) : nil)
    pause = lambda do |step = nil|
      Fiber.yield(step)
      raise Citron::PromptCache::Cancelled if request.cancel && (request.cancel -= 1) <= 0
    end
    limit = random.rand(4).zero? ? 0 : 3
    pin = random.rand(1..ids.size) if limit.zero? && random.rand(2).zero?
    cache.release([Citron::PromptCache.loop_key("k#{random.rand(12)}", loops)]) if random.rand(6).zero?
    request.fiber = Fiber.new do
      cache.generate(ids, limit, sampling: Citron::Sampling.new(temperature: 0), seed: 1, reuse: random.rand(20).positive?, key: key,
                     pause: pause, loops: loops, pin: pin) { |id| request.out << id }
      assert_equal answer(ids, limit, loops), request.out
      @finished += 1
    rescue Citron::PromptCache::Cancelled
      @cancelled += 1
    end
    @requests << request
  end

  # What is parked and pinned fits the budget at every pause. The checkpoints
  # of the slots may come on top, until the server's watcher calls #relieve.
  def check(cache, options)
    assert_operator cache.held_bytes - cache.send(:checkpoint_bytes), :<=, cache.budget
    long, short = pin_sizes(cache).partition { |size| size >= 8192 }
    most = options.fetch(:pins, 0)
    assert_operator long.size, :<=, most
    assert_operator short.size, :<=, 3*most
  end

  def stress(random, **options)
    fake_cache(slots: 4, capacity: 40_000, sessions: 10, ram_mib: 24, kv: 256, state: 64*1024, looped: 'adapter', loop_context: 40_000, **options) do |cache, gpu|
      @requests, @finished, @cancelled = [], 0, 0
      @openings = Array.new(5) { |i| text(3000+5000*i) }
      @histories = {nil=>text(2000)}
      ROUNDS.times do
        start(cache, random) while @requests.size < random.rand(1..4)
        until @requests.size < 4 && random.rand(3).zero?
          @requests.each { |request| request.fiber.resume }
          cache.call if cache.pending?
          @requests.select! { |request| request.fiber.alive? }
          check(cache, options)
          break if @requests.empty?
        end
        next unless random.rand(5).zero?
        cache.relieve
        assert_operator cache.held_bytes, :<=, [cache.budget, cache.send(:checkpoint_bytes)].max
      end
      while @requests.any?
        @requests.each { |request| request.fiber.resume }
        cache.call if cache.pending?
        @requests.select! { |request| request.fiber.alive? }
      end
      assert_equal 0, cache.busy_slots
      refute cache.pending?
      cache.relieve
      assert_operator cache.held_bytes, :<=, cache.budget
      # A looped prompt is read in shorter pieces, on the same grid.
      assert gpu.chunks.all? { |from, _| (from % Citron::PromptCache::LOOP_TURN).zero? } if options[:stable]
      assert_operator @finished, :>, ROUNDS/2
      assert_operator @cancelled, :>, 0
      cache.stats.to_h
    end
  end

  {plain: {}, grid: {stable: 2048}, unshared: {share: false}, thin: {park_thin: true}, thin_grid: {park_thin: true, stable: 2048},
   hold: {hold: 30}, hold_grid: {hold: 30, stable: 2048}}.each do |name, options|
    [0, 1, 3].each do |pins|
      next if options[:hold] && pins.zero?
      define_method("test_#{name}_with_#{pins}_pins") do
        stats = stress(Random.new(SEED), pins: pins, **options)
        assert_operator stats[:evictions]['bytes'], :>, 0
        assert_operator stats[:opening_holds], :>, 0 if options[:hold]
        pins.zero? ? assert_equal(0, stats[:pin_restores]) : assert_operator(stats[:pin_restores], :>, 0)
      end
    end
  end
end
