require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/fake_gpu'

# Which openings are pinned, and which pins make way for others.
class PinsTest < Minitest::Test
  include FakeGpu

  def sizes(store) = store.pins.map { |pin| pin.tokens.size }

  # Nothing in a slot or in the store: whoever comes next reads it all.
  def forget(caches, store)
    caches.each { |cache| cache.slots.times { |s| cache.send(:activate, s); cache.send(:empty_slot, s) } }
    store.entries.clear
  end

  # One conversation at an earlier and a later turn, each time from nothing, as
  # after a rewrite or an eviction. On any GPU it is the same one.
  def test_one_conversation_read_again_is_not_two
    fake_caches(gpus: 2, pins: 2, share: false) do |caches, _, store|
      long = -> { sizes(store).select { |size| size >= 8192 } }
      mine = text(20_000)
      caches.each do |cache|
        warm(cache, mine+text(500), 'mine')
        forget(caches, store)
        warm(cache, mine+text(900), 'mine')
        forget(caches, store)
      end
      assert_empty long.call
      # A second one that opens like it is what makes the opening worth a pin.
      warm(caches[1], mine.first(9000)+text(500), 'other')
      assert_equal [8192], long.call
      assert_equal ['pin', 8192], [warm(caches[0], mine.first(8500)+text(20), 'third').path, caches[0].cached_tokens]
    end
  end

  # What tells conversations apart where there is no key is how they go on.
  def test_conversations_without_a_key_still_share_an_opening
    [[nil, nil], ['K', nil], [nil, 'K']].each do |keys|
      fake_caches(pins: 2, share: false) do |(cache), _, store|
        opening = text(9000)
        first, second = Array.new(2) { opening+text(300) }
        warm(cache, first, keys[0])
        forget([cache], store)
        assert_empty sizes(store)
        warm(cache, second, keys[1])
        assert_equal [8192], sizes(store), keys.inspect
      end
    end
  end

  # Short openings are many and cheap, and agents that share a key have them in
  # common: two agents of one key still make one.
  def test_two_agents_of_one_key_share_a_short_opening
    fake_caches(pins: 2) do |(cache), _, store|
      opening = text(4100)
      2.times { warm(cache, opening+text(3000), 'stage').then { forget([cache], store) } }
      assert_equal [4096], sizes(store)
    end
  end

  # Two that run at once are two agents, whatever their key says.
  def test_two_agents_of_one_key_that_run_at_once_share_a_long_opening
    fake_caches(slots: 2, pins: 2, share: false) do |(cache), _, store|
      opening = text(9000)
      agents = Array.new(2) do
        Fiber.new { cache.generate(opening+text(300), 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: 'stage', pause: ->(*) { Fiber.yield }); nil }
      end
      while agents.any?
        agents.each(&:resume)
        agents.select!(&:alive?)
      end
      assert_equal [8192], sizes(store)
    end
  end

  # When places run out, a long opening keeps one, not one for each multiple of
  # 8192 inside it.
  def test_one_long_opening_takes_one_place
    [nil, 2048].each do |grid|
      fake_caches(pins: 3, share: false, stable: grid) do |(cache), (gpu), store|
        opening = text(30_000)
        unrelated = Array.new(2) { text(9000) }
        2.times { |i| warm(cache, unrelated[0]+text(50), "u#{i}") }
        2.times { |i| warm(cache, opening+text(500), "run#{i}") }
        # The pin of another opening was used less recently, but made way for no part of this one.
        assert_equal [8192, 16_384, 24_576], sizes(store)
        assert_equal unrelated[0].first(8192), store.pins[0].tokens
        2.times { |i| warm(cache, unrelated[1]+text(50), "v#{i}") }
        assert_equal [8192, 24_576, 8192], sizes(store)
        before = gpu.prefilled
        warm(cache, opening+text(500), 'run3')
        assert_equal 30_499-24_576, gpu.prefilled-before
      end
    end
  end

  # Where conversations parted, others will: that pin stays inside a longer one,
  # also where it happens to be at a multiple of 8192.
  def test_the_places_where_conversations_part_stay
    [8192, 10_240].each do |parted|
      fake_caches(pins: 2, stable: 2048) do |(cache), _, store|
        tools = text(parted)
        warm(cache, tools+text(9000), 'other run')
        docs = tools+text(20_480)
        warm(cache, docs+text(3000), 'stage 1')
        assert_includes sizes(store), parted
        warm(cache, docs+text(3000), 'stage 2')
        assert_equal [parted, parted+20_480], sizes(store).sort
      end
    end
  end

  # The opening is planned, but too large to be pinned: the multiples of 8192
  # inside it serve instead.
  def test_an_opening_that_is_too_large_leaves_the_ones_inside_it
    fake_caches(pins: 4, kv: 1024, store: fake_store(ram_mib: 80)) do |(cache), _, store|
      opening = text(24_000)
      2.times { |i| warm(cache, opening+text(500), "run#{i}") }
      assert_equal [8192, 16_384], sizes(store)
    end
  end

  # A conversation that shares only the start of a long opening begins there.
  def test_a_long_opening_leaves_the_pins_inside_it_while_there_is_room
    fake_caches(pins: 8, share: false, stable: 2048) do |(cache), _, store|
      opening = text(20_000)
      3.times { |i| warm(cache, opening+text(500), "run#{i}") }
      forget([cache], store)
      warm(cache, opening.first(9000)+text(5000), 'other')
      assert_equal 8192, cache.cached_tokens
    end
  end

  def pin(tokens, origin = nil, layout = [:plain]) = Citron::PromptCache::Parked.new(nil, tokens, [], [], nil, {}, 100, false, layout, nil, origin)

  def test_which_pin_makes_way_first
    store = fake_store
    opening = text(40_000)
    kept = [pin(opening.first(8192), :asked), pin(opening.first(16_384), nil, [:looped]), pin(opening.first(9000)), pin(opening.first(6144)),
            pin(opening.first(16_384), :parted), pin(text(8192))]
    gone = pin(opening.first(24_576))
    [*kept, gone].each { |entry| store.pin(entry, 8, nil) }
    # A short one replaces nothing.
    store.pin(pin(opening.first(2048)), 8, nil)
    assert_equal 8, store.pins.size
    assert_includes sizes(store), 24_576
    # No room for a seventh long one: that made on the way to it goes, though
    # others were used less recently.
    store.pin(pin(opening), 6, nil)
    assert_equal [8192, 16_384, 9000, 6144, 16_384, 8192, 2048, 40_000], sizes(store)
    # Then those of the server, and a client's last.
    3.times { store.pin(pin(text(9500), :asked), 6, nil) }
    assert_equal [8192, 6144, 8192, 2048, 40_000, 9500, 9500, 9500], sizes(store)
  ensure
    store&.close
  end

  # A client knows what it will ask for; the server only guesses. But one place
  # is always left for a guess.
  def test_pins_asked_for_go_after_the_others
    fake_caches(pins: 3, share: false) do |(cache), _, store|
      asked = Array.new(3) { text(9000) }
      pinned = -> { store.pins.map { |entry| entry.tokens.first } }
      ask = ->(i) { warm(cache, asked[i]+[1], nil, pin: 9000) }
      ask.(0)
      guesses = Array.new(3) { guess(cache) }
      assert_equal [asked[0].first, *guesses.last(2)], pinned.call
      ask.(1)
      assert_equal [asked[0].first, guesses[2], asked[1].first], pinned.call
      last = guess(cache)
      assert_equal [asked[0].first, asked[1].first, last], pinned.call
      # Among themselves the one unused for longest goes.
      warm(cache, asked[0]+text(50), 'user')
      ask.(2)
      assert_equal [last, asked[0].first, asked[2].first], pinned.call
    end
  end

  # With a single place the client keeps it, and nothing is copied for a guess.
  def test_the_only_place_is_the_client_s
    fake_caches(pins: 1, share: false) do |(cache), (gpu), store|
      opening = text(9000)
      warm(cache, opening+[1], nil, pin: 9000)
      gpu.stub(:transfer_kv, ->(_, _, stored = nil) { flunk 'copied a pin that cannot stay' unless stored }) { cache.stub(:park, nil) { guess(cache) } }
      assert_equal [opening.first], store.pins.map { |entry| entry.tokens.first }
    end
  end

  # An opening that two conversations pass: the first token of its pin.
  def guess(cache)
    opening = text(9000)
    2.times { |i| warm(cache, opening+text(50), "g#{i}#{opening.first}") }
    opening.first
  end

  # One that was there already is the client's from then on, after a restart too.
  def test_a_pin_that_a_client_asks_for_later_is_its_own
    Dir.mktmpdir('citron-disk') do |dir|
      disk = -> { Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm') }
      opening = text(8192)
      fake_caches(pins: 2, share: false) do |(cache), _, store|
        store.disk = disk.call
        2.times { |i| warm(cache, opening+text(50), "g#{i}") }
        assert_equal [nil], store.pins.map(&:origin)
        assert_equal 8192, warm(cache, opening+[1], nil, pin: 8192).pinned
        assert_equal [:asked], store.pins.map(&:origin)
        store.persist(Float::INFINITY)
      end
      fake_caches(pins: 2, share: false) do |(cache), _, store|
        store.disk = disk.call
        assert_equal 'pin', warm(cache, opening+text(50), 'g3').path
        assert_equal [:asked], store.pins.map(&:origin)
      end
    end
  end
end
