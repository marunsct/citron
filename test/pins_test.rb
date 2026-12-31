require 'minitest/autorun'
require_relative 'support/fake_gpu'
require_relative '../lib/citron/server'

# --pin-prefixes: which openings are pinned, who starts from them, and which
# pins make way for others.
class PinsTest < Minitest::Test
  include FakeGpu

  def long(cache) = pin_sizes(cache).select { |size| size >= 8192 }

  def test_no_opening_is_pinned_unless_asked_for
    fake_cache(share: false) do |cache, gpu|
      opening = text(20_000)
      3.times { |i| warm(cache, opening+text(500), "run#{i}") }
      assert_empty pin_sizes(cache)
      assert_equal 3*20_499, gpu.prefilled
      assert_equal 0, cache.occupancy[:pin_entries]
    end
  end

  # One conversation at an earlier and a later turn, each time from nothing, as
  # after a rewrite or an eviction.
  def test_one_conversation_read_again_is_not_two
    fake_cache(pins: 2, share: false) do |cache, _|
      mine = text(20_000)
      [500, 900, 1300].each do |more|
        warm(cache, mine+text(more), 'mine')
        forget(cache)
      end
      assert_empty long(cache)
      # A second one that opens like it is what makes the opening worth a pin.
      warm(cache, mine.first(9000)+text(500), 'other')
      assert_equal [8192], long(cache)
      assert_equal ['pin', 8192], [warm(cache, mine.first(8500)+text(20), 'third').path, cache.cached_tokens]
      assert_equal 1, cache.stats.to_h[:pin_restores]
    end
  end

  # What tells conversations apart where there is no key is how they go on.
  def test_conversations_without_a_key_share_an_opening
    [[nil, nil], ['K', nil], [nil, 'K']].each do |keys|
      fake_cache(pins: 2, share: false) do |cache, _|
        opening = text(9000)
        warm(cache, opening+text(300), keys[0])
        forget(cache)
        assert_empty pin_sizes(cache)
        warm(cache, opening+text(300), keys[1])
        assert_equal [8192], pin_sizes(cache), keys.inspect
      end
    end
  end

  # Short openings are many and cheap, and agents that share a key have them in
  # common: two agents of one key still make one.
  def test_two_agents_of_one_key_share_a_short_opening
    fake_cache(pins: 2) do |cache, _|
      opening = text(4100)
      2.times { warm(cache, opening+text(3000), 'stage').then { forget(cache) } }
      assert_equal [4096], pin_sizes(cache)
      warm(cache, opening+text(3000), 'stage')
      assert_equal 4096, cache.cached_tokens
    end
  end

  # Two that run at once are two agents, whatever their key says.
  def test_two_agents_of_one_key_that_run_at_once_share_a_long_opening
    fake_cache(slots: 2, pins: 2, share: false) do |cache, _|
      opening = text(9000)
      agents = Array.new(2) { Fiber.new { warm(cache, opening+text(300), 'stage', pause: ->(*) { Fiber.yield }) } }
      agents.each { |agent| agent.resume if agent.alive? } while agents.any?(&:alive?)
      assert_equal [8192], pin_sizes(cache)
    end
  end

  # When places run out, a long opening keeps one, not one for each multiple of
  # 8192 inside it.
  def test_one_long_opening_takes_one_place
    [nil, 2048].each do |grid|
      fake_cache(pins: 3, share: false, stable: grid) do |cache, gpu|
        opening = text(30_000)
        unrelated = Array.new(2) { text(9000) }
        2.times { |i| warm(cache, unrelated[0]+text(50), "u#{i}") }
        2.times { |i| warm(cache, opening+text(500), "run#{i}") }
        # The pin of another opening was used less recently, but made way for no part of this one.
        assert_equal [8192, 16_384, 24_576], pin_sizes(cache)
        assert_equal unrelated[0].first(8192), pins(cache).entries[0].tokens
        2.times { |i| warm(cache, unrelated[1]+text(50), "v#{i}") }
        assert_equal [8192, 24_576, 8192], pin_sizes(cache)
        before = gpu.prefilled
        warm(cache, opening+text(500), 'run3')
        assert_equal 30_499-24_576, gpu.prefilled-before
      end
    end
  end

  # Where two conversations part, the opening is pinned at once, and it stays
  # inside a longer one, also where it happens to be at a multiple of 8192.
  def test_the_places_where_conversations_part_stay
    [8192, 10_240].each do |parted|
      fake_cache(pins: 2, stable: 2048) do |cache, _|
        tools = text(parted)
        warm(cache, tools+text(9000), 'other run')
        docs = tools+text(20_480)
        warm(cache, docs+text(3000), 'stage 1')
        assert_includes pin_sizes(cache), parted
        warm(cache, docs+text(3000), 'stage 2')
        assert_equal [parted, parted+20_480], pin_sizes(cache).sort
        assert_equal 2, cache.stats.to_h[:opening_pins]
      end
    end
  end

  # Exactly there without a grid, at the last grid point before it with one,
  # and never where the prompt would not have stopped otherwise with one.
  def test_the_place_is_on_the_grid
    [[nil, 5000], [2048, 4096]].each do |grid, position|
      fake_cache(slots: 2, pins: 2, stable: grid) do |cache, gpu|
        opening = text(5000)
        # Both in slots: nothing is parked that could be copied.
        2.times { |i| warm(cache, opening+text(3000), "a#{i}") }
        assert_equal [position], pin_sizes(cache)
        assert_equal ['pin', position], [warm(cache, opening+text(700), 'a2').path, cache.cached_tokens]
        assert gpu.chunks.all? { |from, _| (from % grid).zero? } if grid
      end
    end
  end

  # The place where they part is too large to be pinned: the multiples of 8192
  # inside it serve instead.
  def test_an_opening_that_is_too_large_leaves_the_ones_inside_it
    fake_cache(pins: 4, kv: 1024, ram_mib: 80) do |cache, _|
      opening = text(24_000)
      2.times { |i| warm(cache, opening+text(500), "run#{i}") }
      assert_equal [8192, 16_384], pin_sizes(cache)
    end
  end

  # A conversation that shares only the start of a long opening begins there.
  def test_a_long_opening_leaves_the_pins_inside_it_while_there_is_room
    fake_cache(pins: 8, share: false, stable: 2048) do |cache, _|
      opening = text(20_000)
      2.times { |i| warm(cache, opening+text(500), "run#{i}") }
      forget(cache)
      warm(cache, opening.first(9000)+text(5000), 'other')
      assert_equal 8192, cache.cached_tokens
    end
  end

  # The conversation's own history is worth more than a pin that is no longer.
  def test_a_conversation_goes_on_from_its_own_history
    fake_cache(slots: 1, pins: 2) do |cache, _|
      opening = text(9000)
      mine = opening+text(2000)
      warm(cache, mine, 'mine')
      warm(cache, opening+text(2000), 'other')
      assert_includes pin_sizes(cache), 9000
      assert_equal ['parked', 10_999], [warm(cache, mine+text(10), 'mine').path, cache.cached_tokens]
      # Rewritten near its start, it goes on from the pin.
      assert_equal ['pin', 9000], [warm(cache, opening+text(4000), 'mine').path, cache.cached_tokens]
    end
  end

  # Nothing computed with one pass serves three, or the other way round.
  def test_plain_and_looped_conversations_have_their_own_pins
    fake_cache(pins: 4, share: false, looped: 'adapter', loop_context: 60_000) do |cache, _|
      opening = text(9000)
      [1, 3].each_with_index do |loops, i|
        2.times { |j| assert_equal 'none', warm(cache, opening+text(300), "#{loops}#{j}", loops: loops).path }
        assert_equal [8192]*(i+1), pin_sizes(cache)
      end
      [1, 3].each do |loops|
        assert_equal 'pin', warm(cache, opening+text(300), "again#{loops}", loops: loops).path
        assert_equal 8192, cache.cached_tokens
      end
    end
  end

  def test_an_opening_with_an_image_is_not_pinned
    [nil, 2048].each do |grid|
      fake_cache(pins: 2, stable: grid) do |cache, gpu|
        opening = text(9000)
        opening[3000, 100] = Array.new(100) { |i| -1-i }
        2.times { |i| warm(cache, opening+text(300), "a#{i}") }
        assert_empty pin_sizes(cache)
        # What comes before the image can be.
        warm(cache, opening.first(2900)+text(4000), 'text')
        assert_equal [grid || 2900], pin_sizes(cache)
        assert_equal 0, gpu.chunks.count { |_, to| to == 9000 }
      end
    end
  end

  # Pins count toward the budget and are the last to go.
  def test_pins_give_way_for_room_after_the_parked_conversations
    fake_cache(slots: 1, pins: 4, kv: 1024, ram_mib: 40, share: false) do |cache, _|
      opening = text(9000)
      2.times { |i| warm(cache, opening+text(300), "a#{i}") }
      6.times { |i| warm(cache, text(8000), "b#{i}") }
      assert_equal [8192], pin_sizes(cache)
      refute_empty parked(cache)
      occupancy = cache.occupancy
      assert_equal [1, 8192*1032+16], occupancy.values_at(:pin_entries, :pin_bytes)
      assert_operator cache.held_bytes, :<=, cache.budget
      # The host runs short: the conversations go, then the pin.
      cache.stub(:budget, 9*1024**2) { cache.relieve }
      assert_equal [0, 1], [parked(cache).size, pin_sizes(cache).size]
      cache.stub(:budget, 1024**2) { cache.relieve }
      assert_empty pin_sizes(cache)
      assert_equal 1, cache.stats.to_h[:evictions]['pin']
    end
  end

  def test_pins_outlive_a_gpu_failure
    fake_cache(pins: 2, share: false) do |cache, gpu|
      opening = text(9000)
      2.times { |i| warm(cache, opening+text(300), "a#{i}") }
      cache.send(:release_graph)
      gpu.instance_variable_set(:@regions, Array.new(4) { FakeGpu::Region.new([], [], 1) })
      assert_equal ['pin', 8192], [warm(cache, opening+text(300), 'a2').path, cache.cached_tokens]
    end
  end

  # What a client asks for with citron.cache_pin.
  def ask(cache, ids, n = ids.size, **options) = warm(cache, ids+[1], nil, pin: n, **options).pinned

  def test_a_client_pins_an_opening_before_a_fan_out
    [[nil, 9000], [2048, 8192]].each do |grid, position|
      fake_cache(pins: 2, stable: grid) do |cache, gpu|
        opening = text(9000)
        assert_equal position, ask(cache, opening)
        # Nothing past the pin was read, and no conversation is left of it.
        assert_equal position, gpu.prefilled
        assert_equal [0]*4, cache.slots.times.map { |s| cache.send(:slot_tokens, s).size }
        assert_empty parked(cache)
        4.times { |i| assert_equal ['pin', position, nil], [warm(cache, opening+text(50), "a#{i}").path, cache.cached_tokens, cache.outcome.pinned] }
        # Again, from the cache.
        before = gpu.prefilled
        assert_equal position, ask(cache, opening)
        assert_equal ['pin', 'no_key', before], [cache.outcome.path, cache.outcome.reason, gpu.prefilled]
        assert_equal position, cache.outcome.to_h[:cache_pinned_tokens]
      end
    end
  end

  def test_a_pin_from_a_conversation_in_a_slot_reads_nothing
    fake_cache(pins: 2, stable: 2048) do |cache, gpu|
      mine = text(9000)
      warm(cache, mine, 'mine')
      assert_equal 8192, ask(cache, mine.first(8500))
      assert_equal 8999, gpu.prefilled
      assert_equal ['live', 8192], [warm(cache, mine+text(9), 'mine').path, cache.cached_tokens]
    end
  end

  # What a conversation without a key holds stays with it.
  def test_a_pin_takes_nothing_from_a_conversation
    fake_cache(slots: 1, pins: 2) do |cache, _|
      mine = text(9000)
      warm(cache, mine)
      assert_equal 5000, ask(cache, mine, 5000)
      assert_equal 8999, warm(cache, mine+text(9)).then { cache.cached_tokens }
    end
  end

  def test_what_cannot_be_pinned_is_read_as_usual
    fake_cache(pins: 0) do |cache, gpu|
      opening = text(9000)
      assert_equal [0, 9000], [ask(cache, opening), gpu.prefilled]
    end
    fake_cache(pins: 2, kv: 1024, ram_mib: 20) do |cache, _|
      picture = text(3000).tap { |ids| ids[5] = -3 }
      assert_equal [0, 0], [ask(cache, text(1000)), ask(cache, picture)]
      # More than a quarter of the cache.
      assert_equal 0, ask(cache, text(9000))
      assert_empty pin_sizes(cache)
      assert_equal 4000, ask(cache, text(4000))
    end
  end

  def test_an_opening_is_pinned_for_looped_conversations
    fake_cache(pins: 2, looped: 'adapter', loop_context: 60_000) do |cache, _|
      opening = text(9000)
      assert_equal 9000, ask(cache, opening, loops: 3)
      assert_equal ['none', 'pin'], [1, 3].map { |loops| warm(cache, opening+text(20), "l#{loops}", loops: loops).path }
    end
  end

  def test_a_cancelled_request_for_a_pin_leaves_none
    fake_cache(slots: 2, pins: 2) do |cache, _|
      opening = text(20_000)
      assert_raises(Citron::PromptCache::Cancelled) { ask(cache, opening, pause: ->(*) { raise Citron::PromptCache::Cancelled }) }
      assert_equal [0, []], [cache.busy_slots, pin_sizes(cache)]
      assert_equal 20_000, ask(cache, opening)
    end
  end

  # An opening that two conversations pass: the first token of its pin.
  def guess(cache)
    opening = text(9000)
    2.times { |i| warm(cache, opening+text(50), "g#{i}#{opening.first}") }
    opening.first
  end

  def firsts(cache) = pins(cache).entries.map { |entry| entry.tokens.first }

  # A client knows what it will ask for; the server only guesses. But one place
  # is always left for a guess.
  def test_pins_asked_for_go_after_the_others
    fake_cache(pins: 3, share: false) do |cache, _|
      asked = Array.new(3) { text(9000) }
      ask(cache, asked[0])
      guesses = Array.new(3) { guess(cache) }
      assert_equal [asked[0].first, *guesses.last(2)], firsts(cache)
      ask(cache, asked[1])
      assert_equal [asked[0].first, guesses[2], asked[1].first], firsts(cache)
      last = guess(cache)
      assert_equal [asked[0].first, asked[1].first, last], firsts(cache)
      # Among themselves the one unused for longest goes.
      warm(cache, asked[0]+text(50), 'user')
      ask(cache, asked[2])
      assert_equal [last, asked[0].first, asked[2].first], firsts(cache)
    end
  end

  # With a single place the client keeps it, and nothing is copied for a guess.
  def test_the_only_place_is_the_client_s
    fake_cache(pins: 1, share: false) do |cache, gpu|
      opening = text(9000)
      ask(cache, opening)
      gpu.stub(:transfer_kv, ->(_, _, stored = nil) { flunk 'copied a pin that cannot stay' unless stored }) { cache.stub(:park, nil) { guess(cache) } }
      assert_equal [opening.first], firsts(cache)
    end
  end

  # One that was there already is the client's from then on.
  def test_a_pin_that_a_client_asks_for_later_is_its_own
    fake_cache(pins: 2, share: false) do |cache, _|
      opening = text(8192)
      2.times { |i| warm(cache, opening+text(50), "g#{i}") }
      assert_equal [nil], pins(cache).entries.map(&:origin)
      assert_equal 8192, ask(cache, opening)
      assert_equal [:asked], pins(cache).entries.map(&:origin)
    end
  end

  def test_the_command_line_and_the_server_pass_the_number_on
    run = ->(*args) { IO.popen([RbConfig.ruby, File.expand_path('../bin/citron', __dir__), '--listen', *args], err: [:child, :out], &:read).lines.first }
    assert_match(/pin-prefixes must be nonnegative/, run.('--pin-prefixes', '-1'))
    assert_match(/missing required option: --model/, run.('--pin-prefixes', '8'))
    model = Struct.new(:metadata, :path).new({'general.name'=>'m'}, 'm')
    pins = lambda do |**options|
      seen = nil
      Citron::GGUF.stub(:new, model) do
        Citron::Generation.stub(:validate_model, nil) do
          Citron::Vocab.stub(:open, nil) do
            Citron::Vocab.stub(:tokens, [1]) do
              Citron::Vocab.stub(:specials, []) do
                Citron::PromptCache.stub(:new, ->(*, pins:, **) { throw :made, seen = pins }) { catch(:made) { Citron::Server.new('m', context_size: 100, **options) } }
              end
            end
          end
        end
      end
      seen
    end
    assert_equal [0, 8], [pins.(), pins.(pin_prefixes: 8)]
  end

  def pin(tokens, origin = nil, layout = [:plain]) = Citron::PromptCache::Parked.new(nil, tokens, [], [], nil, {}, 100, false, layout, origin)

  def test_which_pin_makes_way_first
    kept = Citron::Pins.new(8)
    opening = text(40_000)
    [pin(opening.first(16_384), nil, [:looped]), pin(opening.first(9000), :parted), pin(opening.first(6144)),
     pin(opening.first(16_384), :parted), pin(text(8192)), pin(opening.first(24_576))].each { |entry| assert_empty kept.add(entry) }
    # A short one replaces nothing.
    assert_empty kept.add(pin(opening.first(2048)))
    # No room for a sixth long one: that made on the way to it goes, though
    # others were used less recently.
    kept.instance_variable_set(:@limit, 5)
    assert_equal [24_576], kept.add(pin(opening)).map { |entry| entry.tokens.size }
    assert_equal [16_384, 9000, 6144, 16_384, 8192, 2048, 40_000], kept.entries.map { |entry| entry.tokens.size }
    # Then the one that was not used for longest.
    kept.used(kept.entries.first)
    assert_equal [9000, 6144], 2.times.map { kept.shift.tokens.size }
    assert_equal opening, kept.longest(opening+[1], 40_000, [:plain]).tokens
    assert_equal 16_384, kept.longest(opening, 39_999, [:plain]).tokens.size
  end
end
