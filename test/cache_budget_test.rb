require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/fake_gpu'

# What the cache gives up when it is full, and that it counts all it holds.
class CacheBudgetTest < Minitest::Test
  include FakeGpu

  # A Qwen4-35B-A3B's: rows per token, one recurrent state.
  KV, STATE = 11_500, 60*1024**2
  GIB = 1024**3

  def checkpoints(cache) = cache.instance_variable_get(:@checkpoints).keys

  # 40K-token conversations until the store evicts.
  def full_store(ram_mib: 8192, **options)
    store = fake_store(ram_mib: ram_mib)
    fake_caches(slots: 1, sessions: 1000, state: STATE, kv: KV, store: store, **options) do |(cache), (gpu), _|
      12.times { |i| warm(cache, text(40_000), "old#{i}") }
      assert_operator store.stats.to_h[:evictions]['bytes'], :>, 0
      yield cache, gpu, store
      assert_operator store.held_bytes, :<=, store.budget
    end
  end

  # A long prompt read into a full store pays for its checkpoints with the
  # oldest parked conversations, not with its own ways back.
  def test_a_long_prompt_keeps_ways_back_when_the_store_is_full
    full_store do |cache, gpu, store|
      parked = store.size
      live = text(120_000)
      warm(cache, live, 'live')
      kept = checkpoints(cache)
      # As when thinning out by distance alone: never more to read again than
      # half of the way back.
      (Citron::PromptCache::SPACING...live.size).step(997) do |n|
        nearest = ([0]+kept.select { |at| at <= n }).max
        assert_operator n-nearest, :<=, [Citron::PromptCache::SPACING, (live.size-n)/2].max, "back to #{n}"
      end
      # The newest parked conversations stay.
      assert_operator store.size, :>=, parked-2
      assert_equal 'old11', store.entries[-1].key
      before = gpu.prefilled
      o = warm(cache, live.first(60_000)+[1, 2, 3], 'live')
      assert_operator o.restored_at, :>, 30_000
      assert_operator gpu.prefilled-before, :<, 30_000
    end
  end

  # With nothing parked left to drop, the oldest checkpoints go.
  def test_a_small_budget_still_binds_the_live_conversation
    store = fake_store(ram_mib: 300)
    fake_caches(slots: 1, state: STATE, kv: 8, store: store) do |(cache), _, _|
      warm(cache, text(100_000), 'live')
      assert_operator checkpoints(cache).size, :<=, 5
      assert_includes checkpoints(cache), 99_999
      assert_operator store.held_bytes, :<=, store.budget
    end
  end

  # Two thirds of a parked conversation of 40K tokens are recurrent states.
  # With park_thin the oldest give up those in the middle first.
  def test_parked_conversations_get_thinner_before_they_go
    sizes = [false, true].map do |thin|
      store = fake_store(ram_mib: 8192, park_thin: thin)
      fake_caches(slots: 1, sessions: 1000, state: STATE, kv: KV, store: store) do |(cache), (gpu), _|
        talks = Array.new(12) { text(40_000) }
        talks.each_with_index { |ids, i| warm(cache, ids, "old#{i}") }
        # A checkpoint at the end is the end state itself.
        states = ->(e) { (e.checkpoints.keys | [e.tokens.size]).size }
        counted = ->(e) { gpu.kv_bytes(e.tokens.size) + states.(e)*STATE + e.tokens.size*8 }
        store.entries.each { |e| assert_equal counted.(e), e.bytes }
        assert_operator store.held_bytes, :<=, store.budget
        kept = store.size
        if thin
          oldest = store.entries.first
          assert_equal [36_864, 38_912, 39_999], oldest.checkpoints.keys.last(3)
          assert_operator store.stats.to_h[:thinned_checkpoints], :>, 0
          # The turn after the last prompt still finds it whole, and one that
          # rewrites the end goes back a little.
          i = oldest.key[/\d+/].to_i
          assert_equal 'hit', warm(cache, talks[i]+[1], "old#{i}").reason
          i = store.entries.first.key[/\d+/].to_i
          warm(cache, talks[i].first(39_500)+text(300), "old#{i}")
          assert_equal 38_912, cache.cached_tokens
        end
        kept
      end
    end
    assert_operator sizes[1], :>=, sizes[0]+2
  end

  # Another GPU reads an entry that is thinned meanwhile.
  def test_a_reader_keeps_the_checkpoints_it_was_shown
    store = fake_store(park_thin: true)
    entry = Citron::PromptCache::Parked.new('K', text(40_000), [], 0, nil, (1..15).to_h { |i| [i*2048, i] }, 16*STATE, false, [STATE, 1])
    store.add(entry)
    shown, = store.donor('other', 0) { 2048 }
    store.stub(:budget, 0) { store.send(:thin, entry) }
    assert_equal [8192, 16_384, 24_576, 28_672, 30_720], entry.checkpoints.keys
    assert_equal 6*STATE, entry.bytes
    assert_equal 1, shown.checkpoints.fetch(2048)
  ensure
    store&.close
  end

  # GPU 0 copied its idle conversation to the store; GPU 1's parks push the
  # copy out. GPU 0 must not go on holding its rows, which nothing counts.
  def test_a_dropped_background_copy_is_let_go
    fake_caches(gpus: 2, slots: 2, sync: true, sessions: 1000, state: STATE, kv: KV, store: fake_store(ram_mib: 2048)) do |(a, b), _, store|
      mine = text(100_000)
      warm(a, mine, 'A')
      a.instance_variable_get(:@checkpoints).clear # Leaves the budget to the copy.
      nil while a.sync_step
      held = -> { a.instance_variable_get(:@shadows).compact }
      assert_equal [99_999], held.call.map { |shadow| shadow.kv.size }
      3.times do |i|
        warm(b, text(60_000), "B#{i}")
        b.instance_variable_get(:@checkpoints).clear
      end
      2.times { |i| warm(b, text(10), "C#{i}") }
      assert_equal 1, store.stats.to_h[:evictions]['shadow']
      warm(a, mine+[5, 6, 7], 'A')
      assert_equal 0, held.call.size
      # The conversation itself is whole.
      slot = a.residents.find { |r| r.key == 'A' }
      assert a.move_out(slot.slot, 'A', slot.size)
      assert_equal 'hit', warm(b, mine+[5, 6, 7, 8], 'A').reason
    end
  end

  # One opening pinned for plain and for looped requests.
  def test_the_pins_of_two_layouts_survive_a_restart
    Dir.mktmpdir('citron-disk') do |dir|
      disk = -> { Citron::DiskTier.new(dir, max_mib: 8, ttl_hours: 1, fingerprint: 'm') }
      opening = text(8192)
      saved = disk.call
      [[16, 1], [48, 1, 'loop3']].each do |layout|
        2.times { assert saved.save(Citron::PromptCache::Parked.new(nil, opening, [opening.pack('q*')], 0, nil, {}, 100, false, layout), 'pin') }
      end
      assert_equal 2, saved.size
      store = fake_store
      store.disk = disk.call
      [[16, 1], [48, 1, 'loop3']].each { |layout| store.restore_pins(layout, 8) }
      [[16, 1], [48, 1, 'loop3']].each { |layout| assert_equal layout, store.pin_for(opening+[9, 9], 0, 8193, layout).layout }
      store.close
    end
  end
end
