require 'minitest/autorun'
require_relative 'support/fake_gpu'

# --cache-sessions auto and --cache-park-thin: how many conversations stay.
class CacheLimitsTest < Minitest::Test
  include FakeGpu

  # About those of the real model.
  STATE = 60*1024**2
  KV = 12*1024

  # The states are not made that large.
  class Target < FakeGpu::Target
    def state_bytes(n = loops) = STATE*n
  end

  # Conversations of 40K tokens, one after another over one slot.
  def fill(count, **options)
    fake_cache(slots: 1, target: Target, kv: KV, ram_mib: 8192, **options) do |cache, gpu|
      talks = Array.new(count) { text(40_000) }
      talks.each_with_index { |ids, i| warm(cache, ids, "old#{i}") }
      assert_operator parked(cache).sum(&:bytes), :<=, cache.budget
      yield cache, talks, gpu
    end
  end

  def test_auto_leaves_the_limit_to_the_bytes
    kept = [4, 1000, Float::INFINITY].map { |sessions| fill(12, sessions: sessions) { |cache,| parked(cache).size } }
    assert_equal [3, kept[1]], kept.values_at(0, 2)
    assert_operator kept[1], :>, 3
  end

  def test_the_command_line_checks_the_session_limit
    run = ->(*args) { IO.popen([RbConfig.ruby, File.expand_path('../bin/citron', __dir__), '--listen', '1', *args], err: [:child, :out], &:read).lines.first }
    %w[0 -2 some].each { |v| assert_match(/cache-sessions must be positive or auto/, run.('--cache-sessions', v)) }
    assert_match(/missing required option: --model/, run.('--cache-sessions', 'auto', '--cache-park-thin'))
    assert_match(/missing required option: --model/, run.('--cache-sessions', '16'))
  end

  # Two thirds of a parked conversation of 40K tokens are recurrent states.
  # With park_thin the oldest give up those in the middle first.
  def test_parked_conversations_get_thinner_before_they_go
    kept = [false, true].map do |thin|
      fill(12, sessions: Float::INFINITY, park_thin: thin) do |cache, talks, gpu|
        # A checkpoint at the end is the end state itself.
        states = ->(e) { (e.checkpoints.keys | [e.tokens.size]).size }
        parked(cache).each { |e| assert_equal gpu.kv_bytes(e.tokens.size) + states.(e)*STATE + e.tokens.size*8, e.bytes }
        size = parked(cache).size
        if thin
          oldest = parked(cache).first
          assert_equal [36_864, 38_912, 39_999], oldest.checkpoints.keys.last(3)
          assert_operator cache.stats.to_h[:thinned_checkpoints], :>, 0
          # The turn after the last prompt still finds it whole, and one that
          # rewrites the end goes back a little.
          i = oldest.key[/\d+/].to_i
          assert_equal 'hit', warm(cache, talks[i]+[1], "old#{i}").reason
          i = parked(cache).first.key[/\d+/].to_i
          warm(cache, talks[i].first(39_500)+text(300), "old#{i}")
          assert_equal 38_912, cache.cached_tokens
        else
          assert_equal 0, cache.stats.to_h[:thinned_checkpoints]
        end
        size
      end
    end
    assert_operator kept[1], :>=, kept[0]+2
  end
end
