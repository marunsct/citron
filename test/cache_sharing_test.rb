require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/fake_gpu'

# Agents that share a cache key, and conversations that share an opening:
# what each finds of its own history after another one ran.
class CacheSharingTest < Minitest::Test
  include FakeGpu

  def parked(store) = store.entries.map { |e| [e.key, e.tokens.size] }

  # Two other runs take both slots, so that whatever held them is parked.
  def crowd_out(cache)
    2.times { |i| warm(cache, text(5000), "crowd#{@crowd = (@crowd || 0)+1}") }
  end

  def test_the_common_prefix_of_two_histories
    rng = Random.new(1)
    a = Array.new(3000) { rng.rand(100) }
    [0, 1, 511, 512, 513, 1024, 2047, 2999].each do |n|
      b = a.dup
      b[n] = -1
      assert_equal n, Citron::SessionStore.common_prefix(a, b)
      assert_equal n, Citron::SessionStore.common_prefix(a, a.first(n))
      assert_equal n, Citron::SessionStore.common_prefix(a.first(n), a)
    end
    assert_equal 3000, Citron::SessionStore.common_prefix(a, a.dup)
  end

  # Planning a request must not cost a scan of every parked conversation
  # that merely opens like it, under the lock both GPUs' threads take.
  def test_a_continued_conversation_does_not_scan_the_others
    opening = text(16_384)
    fake_caches(pins: 8) do |(cache), _, store|
      40.times do |i|
        tokens = opening+text(24_000)
        store.add(Citron::PromptCache::Parked.new("other#{i}", tokens, tokens.dup, 0, nil, {8192=>[8192,nil], 16_384=>[16_384,nil]}, 1, false,
                                                  cache.send(:layout)))
      end
      mine = opening+text(80_000)
      warm(cache, mine, 'mine')
      scanned = []
      Citron::SessionStore.stub(:common_prefix, ->(a, b) { scanned << a.size; [a.size, b.size].min.times.find { |i| a[i] != b[i] } || [a.size, b.size].min }) do
        assert_equal 'hit', warm(cache, mine+text(1500), 'mine').reason
      end
      refute_includes scanned, 40_384
      times = Array.new(5) do
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
        cache.send(:select_session, 'mine', mine, mine.size-1, true)
        Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)-started
      end
      assert_operator times.min, :<, 5
    end
  end
end
