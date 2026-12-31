require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/prompt_cache'

class StablePrefillTest < Minitest::Test
  # Each KV row is [token, the dispatch that computed it], so two runs of a
  # prompt can be compared by how their prefixes were computed.
  class Target
    attr_reader :tokens, :rows
    attr_accessor :sampling
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(into: nil) = @rows.first(position).dup
    def rewind(n, state)
      @tokens.slice!(n..)
      raise 'wrong rows' unless @rows.first(n).map(&:first) == @tokens && @rows.first(n) == (state || [])
    end
    def prefill(ids)
      n = position
      ids.each_with_index { |id, i| @rows[n+i] = [id, [n, ids.size]] }
      @tokens.concat(ids)
      yield n, ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      stored_tokens ? @rows = data.first(n) : data.concat(@rows.first(n))
    end
  end

  def with_cache(grid, pins: 0, slots: 1)
    target = Target.new
    cache = Citron::PromptCache.new(nil, nil, 65_536, sessions: 8, ram_mib: 64, pins: pins, stable: grid)
    open = ->(*, **, &ready) { ready.call(target) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache, target }
  ensure
    cache.close
  end

  def prefill(cache, ids, key=nil, reuse: true)
    cache.generate(ids, 0, sampling: Citron::Sampling.new, seed: 1, reuse: reuse, key: key)
    cache.cached_tokens
  end

  def text(tag, n) = Array.new(n) { |i| tag*100_000+i }

  # The dispatches behind the prompt (all but its last token), and how many
  # tokens came from the cache.
  def run_after(grid, history, prompt, key, pins: 0)
    with_cache(grid, pins: pins) do |cache, target|
      history.each { |ids, k| prefill(cache, ids, k) }
      cached = prefill(cache, prompt, key)
      return [target.rows.first(prompt.size-1), cached]
    end
  end

  def assert_stable(history, prompt, key, pins: 0, reused: true)
    cold, = run_after(2048, [], prompt, key, pins: pins)
    warm, cached = run_after(2048, history, prompt, key, pins: pins)
    assert_operator cached, :>, 0 if reused
    assert_equal 0, cached % 2048
    assert_equal cold, warm
  end

  def test_a_conversation_that_diverged
    p = text(1, 30_000)
    [4163, 8192, 11_000, 29_000].each do |k|
      assert_stable([[p.first(k)+text(2, 500), 'a']], p, 'a')
    end
  end

  def test_the_next_turn_of_a_conversation
    p = text(1, 30_000)
    [2500, 9000, 20_000].each { |m| assert_stable([[p.first(m), 'a']], p, 'a') }
  end

  def test_a_prefix_of_a_longer_prompt
    p = text(1, 40_000)
    assert_stable([[p, 'a']], p.first(10_000), 'a')
    assert_stable([[p, 'a']], p.first(30_000)+text(2, 100), 'a')
  end

  def test_openings_shared_with_other_keys
    opening = text(1, 4163)
    history = [[opening+text(2, 3000), 'b'], [opening+text(3, 3000), 'c']]
    prompt = opening+text(4, 3000)
    [0, 8].each { |pins| assert_stable(history, prompt, 'd', pins: pins) }
  end

  def test_without_a_grid_the_dispatches_depend_on_the_history
    p = text(1, 30_000)
    cold, = run_after(nil, [], p, 'a')
    warm, = run_after(nil, [[p.first(9000), 'a']], p, 'a')
    refute_equal cold, warm
  end

  # Records which positions it holds, as the drafter's state does.
  class Drafter
    attr_reader :held
    def initialize = @held = []
    def inject(pos, n, data=nil, source_row: 0, defer: false)
      raise 'nonconsecutive draft features' unless @held.empty? || pos == @held.last+1
      @held.concat((pos...pos+n).to_a)
    end
    def flush_injection = nil
    def rewind(state) = @held = state ? state.dup : []
    def snapshot = @held.dup
    def state_bytes = 16
  end

  def drafter_state(history, prompt)
    with_cache(2048) do |cache, _|
      cache.prepare(nil, prompt)
      drafter = Drafter.new
      cache.instance_variable_set(:@drafter, drafter)
      history.each { |ids, k| prefill(cache, ids, k) }
      prefill(cache, prompt, 'a')
      return drafter.held.last(2048)
    end
  end

  def test_the_drafter_holds_the_same_tokens_whatever_was_cached
    p = text(1, 30_000)
    cold = drafter_state([], p)
    assert_equal 2048, cold.size
    assert_equal cold, drafter_state([[p.first(9000), 'a']], p)
    assert_equal cold, drafter_state([[p+text(2, 10_000), 'a']], p)
  end

  def test_the_graphs_do_not_depend_on_the_first_prompt
    [[nil, 4999], [2048, 0]].each do |grid, expected|
      seen = nil
      cache = Citron::PromptCache.new(nil, nil, 65_536, stable: grid)
      open = ->(*, **options, &ready) { seen = options[:prompt_tokens]; ready.call(Target.new) }
      Citron::Qwen4Verifier.stub(:open, open) { cache.prepare(nil, Array.new(5000, 1)) }
      assert_equal expected, seen
      cache.close
    end
  end

  def test_the_grid_must_divide_the_fine_spacing
    [3000, 4096, 0].each { |grid| assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 4096, stable: grid) } }
  end
end
