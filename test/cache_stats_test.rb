require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/prompt_cache'

# Prompt cache counters and per-request miss reasons (CacheStats). They
# only observe: every scenario here also checks the cached token counts
# that the cache served before they existed.
class CacheStatsTest < Minitest::Test
  # Attention rows by position; recurrent state rewinds only to a checkpoint.
  class Target
    attr_reader :tokens
    attr_accessor :sampling
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(into: nil) = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      stored_tokens ? @rows = data.first(n) : data.concat(@rows.first(n))
    end
  end

  class Timings
    attr_accessor :cache_outcome
    def start_prompt(*) = nil
    def advance_prompt(*) = nil
    def finish_prompt = nil
  end

  def with_cache(sessions: 4, ram_mib: 8192)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache, cache.store.stats }
  ensure
    cache.close
  end

  # Prefill ids; returns [cached tokens, outcome].
  def warm(cache, ids, key = nil, reuse: true, header: nil)
    timings = Timings.new
    cache.generate(ids,0,sampling:Citron::Sampling.new,seed:1,reuse:reuse,key:key,timings:timings,header:header)
    assert_same cache.outcome, timings.cache_outcome
    [cache.cached_tokens, timings.cache_outcome]
  end

  def summary(outcome) = outcome.to_a.first(4)

  def test_keyed_conversation_hits_then_diverges_to_a_checkpoint
    with_cache do |c, stats|
      ids = (0...17000).to_a
      n, o = warm(c, ids, 'A')
      assert_equal [0, ['none', 'key_not_found', nil, nil]], [n, summary(o)]
      n, o = warm(c, ids+[5,6], 'A')
      assert_equal [ids.size-1, ['live', 'hit', nil, nil]], [n, summary(o)]
      edit = ids+[5,6]
      edit[12000] = -1
      n, o = warm(c, edit, 'A')
      assert_equal [10240, ['live', 'diverged', 12000, 10240]], [n, summary(o)]
      assert_equal 12000-10240, o.recomputed
      # The cached history was ids+[5] (the last prompt token is not prefilled).
      assert_equal ids.size+1-12000, o.discarded
      assert_equal 'live, diverged at 12000, restored 10240', o.describe

      h = stats.to_h
      assert_equal 3, h[:requests]
      assert_equal({cached: ids.size-1+10240, computed: (ids.size-1)+2+(edit.size-1-10240)}, h[:prompt_tokens])
      assert_equal 12000-10240, h[:recomputed_tokens]
      assert_equal [1, ids.size+1-12000], h.values_at(:divergences, :divergence_discarded_tokens)
      assert_equal({'live'=>2, 'parked'=>0, 'pin'=>0, 'shared'=>0, 'disk'=>0, 'none'=>1}, h[:paths])
    end
  end

  def test_parked_conversation_is_restored_and_counted
    with_cache do |c, stats|
      warm(c, [1,2,3,4], 'A')
      warm(c, [9,9,9,9], 'B') # parks A
      n, o = warm(c, [1,2,3,4,5], 'A')
      assert_equal [3, ['parked', 'hit', nil, nil]], [n, summary(o)]
      h = stats.to_h
      assert_equal [2, 1], h.values_at(:parks, :restores)
    end
  end

  def test_unkeyed_disabled_busy_and_header_reasons
    with_cache do |c, stats|
      assert_equal 'no_key', warm(c, [1,2,3])[1].reason
      assert_equal 2, warm(c, [1,2,3,4])[0]
      assert_equal 'hit', c.outcome.reason
      n, o = warm(c, [1,2,3,4], reuse: false)
      assert_equal [0, ['none', 'cache_prompt_false', nil, nil]], [n, summary(o)]

      assert stats.begin_key('K').equal?(false)
      assert_equal 'key_busy', warm(c, [7,8,9], 'K')[1].reason
      stats.end_key('K')
      assert_equal 1, stats.to_h[:key_busy]

      warm(c, [3,1,4,1,5,9], 'T', header: 1)
      n, o = warm(c, [3,1,4,1,5,9,2], 'T', header: 1)
      assert_equal [5, 'hit'], [n, o.reason]
      n, o = warm(c, [8,1,4,1,5,9,2], 'T', header: 2)
      assert_equal [0, ['none', 'tools_or_effort_changed', 0, 0]], [n, summary(o)]
    end
  end

  # One key, two agents (a stage and its subagent) with their own system
  # prompt and tools: each returns to its own history.
  # Checkpoints every FINE_SPACING tokens near the end of each prompt stay
  # while they are within FINE_WINDOW of the end: an edit to the previous
  # turn rolls back to just before it.
  def test_an_edit_near_the_end_rolls_back_at_most_the_fine_spacing
    with_cache do |c, stats|
      turn1 = (0...30000).to_a
      warm(c, turn1, 'A')
      turn2 = turn1 + (50_000...53_000).to_a
      warm(c, turn2, 'A')
      # The harness rewrites the first turn's end (a reminder it dropped).
      edit = turn2.dup
      edit[29_500] = -1
      n, o = warm(c, edit, 'A')
      assert_equal [28_672, ['live', 'diverged', 29_500, 28_672]], [n, summary(o)]
      # Far from the end, only the 8192 grid is left.
      edit2 = edit + (60_000...80_000).to_a
      warm(c, edit2, 'A')
      edit2[20_000] = -2
      assert_equal 16_384, warm(c, edit2, 'A')[0]
    end
  end

  def test_agents_sharing_a_key_keep_their_own_history
    with_cache do |c, stats|
      main = (0...17000).to_a
      sub = main.first(9) + (100_000...112_000).to_a
      warm(c, main, 'S', header: 1)
      n, o = warm(c, sub, 'S', header: 2)
      assert_equal [0, ['none', 'tools_or_effort_changed', 9, 0]], [n, summary(o)]
      n, o = warm(c, main+[5], 'S', header: 1)
      assert_equal [main.size-1, ['parked', 'hit', nil, nil]], [n, summary(o)]
      n, o = warm(c, sub+[5], 'S', header: 2)
      assert_equal [sub.size-1, ['parked', 'hit', nil, nil]], [n, summary(o)]
      # A late edit in the main branch is a divergence, not a header change.
      edit = main+[5,6]
      edit[12000] = -1
      n, o = warm(c, edit, 'S', header: 1)
      assert_equal [10240, ['parked', 'diverged', 12000, 10240]], [n, summary(o)]
      h = stats.to_h
      assert_equal 4, h[:branches]
      assert_equal 0, h[:evictions]['replaced']
    end
  end

  def test_a_key_keeps_at_most_four_branches_and_replaces_older_states_of_one
    with_cache(sessions: 8) do |c, stats|
      branches = (0...5).map { |b| [7, b] + Array.new(30) { |i| b*100+i } }
      branches.each { |ids| warm(c, ids, 'S') }
      warm(c, [9,9,9], 'T') # parks the last branch
      parked = c.store.entries.select { |e| e.key == 'S' }
      assert_equal 4, parked.size
      assert_equal 1, stats.to_h[:evictions]['replaced']
      # The oldest branch went.
      refute parked.any? { |e| e.tokens.first(2) == [7,0] }
      # The same branch parked again replaces its older state.
      warm(c, branches[4]+[1], 'S')
      warm(c, [9,9,9,9], 'T')
      assert_equal 4, c.store.entries.count { |e| e.key == 'S' }
    end
  end

  def test_evicted_key_is_reported_once
    with_cache(sessions: 2) do |c, stats|
      %w[A B C].each { |k| warm(c, [1,k.ord,3], k) }
      # One parked entry at most: A went when B was parked.
      assert_equal 1, stats.to_h[:evictions]['count']
      n, o = warm(c, [1,'A'.ord,3], 'A')
      assert_equal [0, 'evicted'], [n, o.reason]
      warm(c, [1,'D'.ord,3], 'D')
      warm(c, [1,'E'.ord,3], 'E')
      # A was parked again (and evicted again) after the first report.
      assert_equal 'evicted', warm(c, [1,'A'.ord,3], 'A')[1].reason
      assert_equal 'key_not_found', warm(c, [1,'Z'.ord,3], 'Z')[1].reason
    end
  end

  def test_byte_budget_evictions_and_occupancy
    with_cache(ram_mib: 1) do |c, stats|
      ids = Array.new(27000, 7)
      %w[A B C D].each { |key| warm(c, ids, key) }
      evictions = stats.to_h[:evictions]
      assert_operator evictions['bytes'], :>, 0
      assert_equal 0, evictions['count']
      occupancy = c.store.occupancy
      assert_equal c.store.entries.size, occupancy[:parked_entries]
      assert_operator occupancy[:parked_bytes] + occupancy[:checkpoint_bytes], :<=, occupancy[:budget_bytes]
    end
  end

  def test_prometheus_text
    stats = Citron::CacheStats.new
    stats.request(Citron::CacheStats::Outcome.new('live', 'diverged', 100, 64, 36, 50), cached: 64, computed: 40)
    stats.evicted('bytes', 'A')
    text = stats.prometheus({parked_bytes: 10, parked_entries: 1, shadow_bytes: 0, shadow_entries: 0, pin_bytes: 0, pin_entries: 0,
                             checkpoint_bytes: 3, budget_bytes: 100, limit_bytes: 200})
    assert_includes text, "# TYPE citron_prompt_tokens_total counter\n"
    assert_includes text, %(citron_prompt_tokens_total{source="cached"} 64\n)
    assert_includes text, %(citron_prompt_tokens_total{source="computed"} 40\n)
    assert_includes text, %(citron_prompt_cache_reason_total{reason="diverged"} 1\n)
    assert_includes text, %(citron_prompt_cache_path_total{path="live"} 1\n)
    assert_includes text, "citron_prompt_cache_recomputed_tokens_total 36\n"
    assert_includes text, %(citron_prompt_cache_evictions_total{cause="bytes"} 1\n)
    assert_includes text, %(citron_prompt_cache_store_bytes{kind="checkpoint"} 3\n)
    assert_includes text, "citron_prompt_cache_store_limit_bytes 200\n"
    # Every sample line names a metric declared above it.
    declared = text.scan(/^# TYPE (\S+)/).flatten
    text.lines.reject { |l| l.start_with?('#') }.each { |l| assert_includes declared, l[/\A[a-z_]+/] }
    assert_equal 'bytes', stats.take_evicted('A')
    assert_nil stats.take_evicted('A')
  end
  def test_generation_time_and_reasoning_are_exported
    stats = Citron::CacheStats.new
    stats.generation(prefill_ms: 1500, decode_ms: 4000, tokens: 300, reasoning: 200, budget_ended: true)
    stats.generation(prefill_ms: 500, decode_ms: 1000, tokens: 50, reasoning: 0)
    g = stats.to_h[:generation]
    assert_equal({prefill_seconds: 2.0, decode_seconds: 5.0, tokens: 350, reasoning_tokens: 200, budget_ends: 1}, g)
    text = stats.prometheus
    assert_match(/^citron_decode_seconds_total 5.0$/, text)
    assert_match(/^citron_prefill_seconds_total 2.0$/, text)
    assert_match(/^citron_generated_tokens_total\{phase="answer"\} 150$/, text)
    assert_match(/^citron_reasoning_budget_ends_total 1$/, text)
    assert_match(/^citron_prompt_cache_path_total\{path="shared"\} 0$/, text)
  end
end
