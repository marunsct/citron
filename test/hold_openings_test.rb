require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/fake_gpu'
require_relative '../lib/citron/server'

# --hold-openings: conversations that start together and open alike. One reads
# the opening, the others wait for it and start from there.
class HoldOpeningsTest < Minitest::Test
  include FakeGpu

  # Requests that take turns at their pauses, as SlotScheduler gives them.
  class Turns
    Request = Struct.new(:timings, :fiber, :cancelled, :error, :finished) do
      def outcome = timings.cache_outcome
      def cached = timings.cache_n
    end
    attr_reader :requests

    def initialize = (@requests, @turn = [], 0)

    # Start reading ids; it may be cancelled at its next pause.
    def start(cache, ids, key, **options)
      request = Request.new(Citron::Server::Timings.new)
      pause = lambda do |_step = nil|
        Fiber.yield
        raise Citron::PromptCache::Cancelled if request.cancelled
      end
      request.fiber = Fiber.new do
        cache.generate(ids, 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: key, pause: pause,
                       timings: request.timings, **options)
      rescue StandardError => e
        request.error = e
      ensure
        request.finished = @turn
      end
      @requests << request
      request
    end

    def turn
      @turn += 1
      @requests.select { |r| r.fiber.alive? }.each { |r| r.fiber.resume }
    end

    # Fails where a request would wait for ever.
    def finish
      1000.times { return self if @requests.none? { |r| r.fiber.alive? } || !turn }
      raise 'a request never ended'
    end
  end

  def together(*prompts, cache:, **options)
    Turns.new.tap { |turns| prompts.each_with_index { |ids, i| turns.start(cache, ids, "agent#{i}", **options) } }.finish
  end

  def test_agents_that_start_together_read_what_they_share_once
    [[nil, 24_100], [2048, 22_528], [512, 24_064]].each do |grid, position|
      opening = text(24_100)
      agents = Array.new(4) { opening+text(3000) }
      read = [0, 30].map do |hold|
        fake_cache(pins: 2, stable: grid, hold: hold) do |cache, gpu|
          requests = together(*agents, cache: cache).requests
          assert_empty requests.filter_map(&:error)
          if hold.positive?
            assert_equal [['none', 0], *[['pin', position]]*3], requests.map { |r| [r.outcome.path, r.cached] }
            assert_equal [position], pin_sizes(cache)
            assert_equal [nil, true, true, true], requests.map { |r| r.outcome.held && r.outcome.held >= 0 }
            assert_operator requests[1].outcome.to_h[:cache_held_ms], :>=, 0
            assert_equal 3, cache.stats.to_h[:opening_holds]
          end
          gpu.prefilled
        end
      end
      assert_equal position+4*(27_099-position), read[1]
      assert_operator read[0], :>, 2*read[1]
    end
  end

  # With a grid the GPU reads the same pieces of a prompt as when it is alone, so
  # its logits have the same bits.
  def test_the_pieces_of_a_prompt_are_the_same_with_and_without_a_wait
    opening = text(24_100)
    agents = Array.new(3) { opening+text(3000) }
    fake_cache(pins: 2, stable: 2048, hold: 30) do |cache, gpu|
      pieces = []
      gpu.define_singleton_method(:prefill) do |ids, &block|
        pieces << [position, position+ids.size]
        super(ids, &block)
      end
      together(*agents, cache: cache)
      alone = (0..27_098).step(2048).map { |from| [from, [from+2048, 27_099].min] }
      assert_empty pieces-alone
      assert_equal alone, pieces.uniq.sort
    end
  end

  # Those that wait do not wait for what they do not share.
  def test_a_request_goes_on_where_the_prompts_part
    opening = text(10_240)
    fake_cache(pins: 2, stable: 2048, hold: 30) do |cache, _|
      long, short = together(opening+text(60_000), opening+text(500), cache: cache).requests
      assert_equal ['pin', 10_240], [short.outcome.path, short.cached]
      assert_operator short.finished, :<=, 8
      assert_operator long.finished, :>, 30
    end
  end

  def test_requests_that_share_little_or_nothing_never_wait
    known = text(20_480)
    fake_cache(slots: 4, pins: 2, stable: 2048, hold: 30) do |cache, gpu|
      waited = ->(*prompts) { together(*prompts, cache: cache).requests.map { |r| r.error || r.outcome.held } }
      assert_equal [nil]*3, waited.(*Array.new(3) { text(9000) })
      opening = text(2047)
      assert_equal [nil, nil], waited.(opening+text(9000), opening+text(9000))
      # Images have the same tokens whatever they show.
      picture = text(9000).tap { |ids| ids[5] = -3 }
      assert_equal [nil, nil], waited.(picture+text(50), picture+text(50))
      # The cache serves all but the last 2047 tokens of what they share.
      warm(cache, known+[1], nil, pin: 20_480)
      before = gpu.prefilled
      more = known+text(2000)
      assert_equal [nil, nil], waited.(more+text(3000), more+text(3000))
      assert_equal 2*4999, gpu.prefilled-before
      assert_equal 0, cache.stats.to_h[:opening_holds]
    end
  end

  # A conversation that goes on has more than the opening already.
  def test_a_conversation_that_goes_on_never_waits
    opening = text(12_288)
    mine = opening+text(8000)
    [false, true].each do |parked|
      fake_cache(slots: 3, pins: 1, stable: 2048, hold: 30, share: false) do |cache, _|
        warm(cache, mine, 'mine')
        3.times { |i| warm(cache, text(3000), "x#{i}") } if parked
        pins(cache).entries.clear
        turns = Turns.new
        other = turns.start(cache, opening+text(30_000), 'other')
        turns.turn
        request = turns.start(cache, mine+text(50), 'mine')
        turns.finish
        assert_equal [parked ? 'parked' : 'live', nil], [request.outcome.path, request.outcome.held]
        assert_nil other.error
      end
    end
  end

  # The one that reads goes away, or fails: the next one reads, and the others
  # wait for that.
  def test_a_reader_that_is_cancelled
    opening = text(24_576)
    fake_cache(pins: 2, stable: 2048, hold: 30) do |cache, gpu|
      turns = Turns.new
      first, *others = Array.new(4) { |i| turns.start(cache, opening+text(1000), "agent#{i}") }
      3.times { turns.turn }
      first.cancelled = true
      turns.finish
      assert_kind_of Citron::PromptCache::Cancelled, first.error
      assert_equal [['none', 0], ['pin', 24_576], ['pin', 24_576]], others.map { |r| [r.outcome.path, r.cached] }
      assert_equal 3*2048+24_576+3*999, gpu.prefilled
      # One that waits may go away as well; nobody pins for it.
      pins(cache).entries.clear
      turns = Turns.new
      opening = text(24_576)
      reader, waiting = Array.new(2) { |i| turns.start(cache, opening+text(1000), "more#{i}") }
      3.times { turns.turn }
      waiting.cancelled = true
      turns.finish
      assert_equal [nil, Citron::PromptCache::Cancelled], [reader.error, waiting.error.class]
      assert_empty pins(cache).entries
      assert_equal [false]*4, cache.instance_variable_get(:@busy)
      assert_equal [nil]*4, cache.instance_variable_get(:@reading)
    end
  end

  def test_a_gpu_that_fails_ends_the_wait
    opening = text(24_576)
    fake_cache(pins: 2, stable: 2048, hold: 30) do |cache, gpu|
      turns = Turns.new
      requests = Array.new(3) { |i| turns.start(cache, opening+text(1000), "agent#{i}") }
      2.times { turns.turn }
      gpu.define_singleton_method(:prefill) { |_| raise IOError, 'Vulkan returned -4' }
      turns.finish
      assert_equal [IOError, Citron::PromptCache::Stale, Citron::PromptCache::Stale], requests.map { |r| r.error.class }
      warm(cache, opening+text(1000), 'again')
      assert_equal [0, 25_575], [cache.cached_tokens, cache.instance_variable_get(:@target).prefilled]
    end
  end

  # A reader that is too slow: after so many seconds a request reads for itself.
  def test_nobody_waits_longer_than_the_limit
    opening = text(24_576)
    fake_cache(pins: 2, stable: 2048, hold: 0.05) do |cache, gpu|
      turns = Turns.new
      reader, other = Array.new(2) { |i| turns.start(cache, opening+text(1000), "agent#{i}") }
      turns.turn
      sleep 0.06
      turns.finish
      assert_operator other.outcome.held, :>=, 50
      assert_equal [nil, nil], [reader.error, other.error]
      # What the first one had come to by then was read twice, and no more
      # than a request without this would have read.
      assert_includes 25_576..2*25_575, gpu.prefilled
    end
  end

  # What a looped request reads is of no use to a plain one, nor the other way
  # round, so neither waits.
  def test_plain_and_looped_requests_do_not_wait_for_each_other
    opening = text(12_288)
    [[1, 3], [3, 1]].each do |passes|
      fake_cache(pins: 2, stable: 2048, hold: 30, looped: 'adapter', loop_context: 20_000) do |cache, gpu|
        turns = Turns.new
        requests = passes.each_with_index.map { |loops, i| turns.start(cache, opening+text(1000), "agent#{i}", loops: loops) }
        turns.finish
        assert_equal [nil, nil], requests.map(&:error)
        assert_equal [nil, nil], requests.map { |r| r.outcome.held }
        assert_equal 2*13_287, gpu.prefilled
      end
    end
  end

  # Every slot is taken, one of them reads: all get through.
  def test_all_slots_full_of_one_opening
    opening = text(24_576)
    [2, 8].each do |slots|
      fake_cache(slots: slots, pins: 2, stable: 2048, hold: 30) do |cache, gpu|
        3.times do |round|
          together(*Array.new(slots) { opening+text(1000) }, cache: cache).requests.each { |r| assert_nil r.error }
          parked(cache).clear
          assert_equal 24_576+999*slots*(round+1), gpu.prefilled
        end
      end
    end
  end

  # The slot that waits held a conversation: that one is found meanwhile.
  def test_the_conversation_that_made_way_is_not_lost
    fake_cache(slots: 2, pins: 2, stable: 2048, hold: 30) do |cache, _|
      old = text(9000)
      warm(cache, text(9000), 'older')
      warm(cache, old, 'old')
      opening = text(24_576)
      turns = Turns.new
      2.times { |i| turns.start(cache, opening+text(1000), "agent#{i}") }
      2.times { turns.turn }
      assert_includes parked(cache).map(&:key), 'old'
      refute_includes cache.slots.times.map { |s| cache.send(:slot_key, s) }, 'old'
      turns.finish
      assert_equal ['parked', 'hit'], warm(cache, old+[1], 'old').then { |o| [o.path, o.reason] }
    end
  end

  # Parts of a fan-out share more with each other than with the stage that
  # started them, which is still reading.
  def test_what_the_waiting_ones_share_beyond_the_reader_is_read_once_too
    opening, common = text(12_288), text(8192)
    fake_cache(pins: 4, stable: 2048, hold: 30) do |cache, gpu|
      requests = together(opening+text(9000), *Array.new(3) { opening+common+text(1000) }, cache: cache).requests
      assert_equal [0, 12_288, 20_480, 20_480], requests.map(&:cached)
      assert_equal 12_288+8999+8192+3*999, gpu.prefilled
    end
  end

  # The one that reads parts from an earlier conversation before it parts from
  # the one that waits: both places are pinned.
  def test_the_reader_still_pins_where_it_parts_from_an_earlier_conversation
    tools, docs = text(10_240), text(12_288)
    fake_cache(pins: 4, stable: 2048, hold: 30) do |cache, _|
      warm(cache, tools+text(9000), 'other run')
      requests = together(*Array.new(2) { tools+docs+text(1000) }, cache: cache).requests
      assert_equal [0, 22_528], requests.map(&:cached)
      assert_equal [], [10_240, 22_528] - pin_sizes(cache)
    end
  end

  # Without room for the pin there is nothing to wait for.
  def test_an_opening_that_cannot_be_pinned
    opening = text(24_576)
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 1000, hold: 5) }
    run = ->(*args) { IO.popen([RbConfig.ruby, File.expand_path('../bin/citron', __dir__), '--listen', *args], err: [:child, :out], &:read).lines.first }
    assert_match(/hold-openings must be nonnegative/, run.('--hold-openings', '-1'))
    assert_match(/missing required option: --model/, run.('--hold-openings', '30', '--pin-prefixes', '8'))
    fake_cache(pins: 1, stable: 2048, hold: 30) do |cache, _|
      warm(cache, text(9000), nil, pin: 8192)
      assert_equal [nil, nil], together(opening+[1, 2], opening+[3, 4], cache: cache).requests.map { |r| r.error || r.outcome.held }
      assert_equal([8192], pin_sizes(cache).select { |size| size >= 8192 })
    end
    fake_cache(pins: 1, kv: 1024, stable: 2048, hold: 30, ram_mib: 90) do |cache, _|
      assert_equal [nil, nil], together(opening+[1, 2], opening+[3, 4], cache: cache).requests.map { |r| r.error || r.outcome.held }
    end
  end
end
