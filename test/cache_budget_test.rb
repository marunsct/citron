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
end
