require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/fake_gpu'
require_relative 'support/server_rig'

# What a request learns about a prompt that the cache could not serve whole.
class CacheMissTest < Minitest::Test
  include FakeGpu

  MARK, STOP = -9, -8
  EFFORTS = {101=>'high', 102=>'low'}.freeze

  # A prompt of messages as token lists, led by the template's own message.
  def prompt(effort, tools, *messages)
    [[100, effort, *tools], *messages].flat_map { |m| [MARK, *m, STOP] } + [MARK, 7, 8]
  end

  def parts(*roles)
    messages = roles.map { |role| role.is_a?(Hash) ? role : {'role'=>role} }
    Citron::CacheMiss::Parts.new(MARK, messages) do |ids|
      ids.map { |id| {MARK=>'<', 100=>'effort is set to '}[id] || EFFORTS[id] || " t#{id}" }.join
    end
  end

  def summary(o) = [o.cause, o.part&.values_at(:index, :of, :role), o.lost]

  TURN = %w[system user assistant user].freeze

  def test_which_part_of_a_prompt_changed_and_what_it_cost
    system, user, reply, more = text(3000), text(9000), text(400), text(700)
    # What the prompt's last turn opens with.
    open = [7, 8]
    tools, others = text(200), text(200)
    first = prompt(101, tools, system, user)
    edited = ->(list, at) { list.dup.tap { |copy| copy[at] = 5 } }
    cases = {
      'tools' => [prompt(101, others, system, user, open+reply, more), ['tools_changed', [0, 5, 'tools']]],
      'tools gone' => [prompt(101, [], system, user, open+reply, more), ['tools_changed', [0, 5, 'tools']]],
      'effort' => [prompt(102, tools, system, user, open+reply, more), ['effort_changed', [0, 5, 'header']]],
      'system' => [prompt(101, tools, edited.(system, 9), user, open+reply, more), ['system_changed', [1, 5, 'system']]],
      'earlier' => [prompt(101, tools, system, edited.(user, 8000), open+reply, more), ['earlier_text_changed', [2, 5, 'user']]],
      'reply' => [prompt(101, tools, system, user, open+edited.(reply, 20), more), ['reply_resent_differently', [3, 5, 'assistant']]],
      'another agent' => [prompt(101, tools, text(2000), text(6000), text(300), more), ['new_branch', [1, 5, 'system']]],
      'nothing' => [first, ['none', nil]]
    }
    cases.each do |name, (second, (cause, part))|
      fake_caches do |(cache), (gpu), store|
        o = warm(cache, first, 'K', parts: parts(*TURN.first(2)))
        assert_equal ['new_key', nil, 0], summary(o)
        held = first.size+reply.size
        # The rest of the prompt and the reply, as decoding leaves them.
        gpu.instance_variable_get(:@regions)[0].each { |rows| rows.replace(first+reply) }
        o = warm(cache, second, 'K', parts: parts(*TURN))
        # Another agent's: the opening it shares, which has no checkpoint.
        lost = {'none'=>0, 'new_branch'=>205}.fetch(cause) { held-cache.cached_tokens }
        assert_equal [cause, part, lost], summary(o), name
        assert_equal lost, store.stats.to_h[:lost_tokens].values.sum
        assert_equal held, o.history if o.diverged_at
      end
    end
  end

  # A reply that came back as it was, and one more message.
  def test_a_hit_has_no_cause
    fake_caches do |(cache), _, _|
      first = text(5000)
      warm(cache, first, 'K')
      o = warm(cache, first+text(50), 'K')
      assert_equal ['hit', 'none', 0, nil], [o.reason, o.cause, o.lost, o.part]
      assert_equal({cache_path: 'live', cache_reason: 'hit', cache_cause: 'none', cache_lost_tokens: 0}, o.to_h)
    end
  end

  # On a grid the tail past the last checkpoint is computed again on every
  # turn. That is not a loss that a client could avoid.
  def test_a_grids_own_tail_is_not_lost
    fake_caches(stable: 2048) do |(cache), _, _|
      first = text(5000)
      warm(cache, first, 'K')
      cache.instance_variable_get(:@prompt_ends)[0] = 4500
      o = warm(cache, first.first(4700)+text(900), 'K')
      assert_equal [4096, 'reply_resent_differently', 0], [cache.cached_tokens, o.cause, o.lost]
    end
  end

  def test_evicted_and_busy_keys
    fake_caches(slots: 1, sessions: 2, share: false) do |(cache), _, store|
      mine = text(6000)
      warm(cache, mine, 'K')
      2.times { |i| warm(cache, text(3000), "other#{i}") }
      o = warm(cache, mine+[1], 'K')
      assert_equal ['evicted', 'evicted', 5999], [o.reason, o.cause, o.lost]
      # A sibling is still there, so the reason compares with that one.
      warm(cache, text(6000), 'S')
      sibling = text(6000)
      warm(cache, sibling, 'S')
      store.stats.evicted('bytes', 'S', 5000)
      o = warm(cache, text(7000), 'S')
      assert_equal ['diverged', 'evicted', nil, 5000], [o.reason, o.cause, o.part, o.lost]
      store.stats.begin_key('B')
      assert_equal ['key_busy', 'key_busy', 0], warm(cache, text(100), 'B').then { |b| [b.reason, b.cause, b.lost] }
    end
  end

  # Whoever comes back after their GPU failed learns that the history is gone,
  # not that they changed something.
  def test_what_a_failure_took
    fake_caches do |(cache), (gpu), store|
      mine, other = text(6000), text(5000)
      warm(cache, mine, 'K')
      warm(cache, other, 'L')
      warm(cache, text(3000))
      gpu.define_singleton_method(:prefill) { |_| raise Citron::GpuError, 'Vulkan returned -4' }
      assert_raises(Citron::GpuError) { warm(cache, text(4000), 'M') }
      o = warm(cache, mine+[1], 'K')
      assert_equal ['none', 'evicted', 'evicted', 5999], [o.path, o.reason, o.cause, o.lost]
      assert_equal ['evicted', 4999], warm(cache, other, 'L').then { |l| [l.cause, l.lost] }
      # The request that failed runs again: not a second conversation of its key.
      assert_equal ['evicted', 0], warm(cache, text(100), 'M').then { |m| [m.cause, m.lost] }
      assert_equal 'hit', warm(cache, mine+[1, 2], 'K').reason
      assert_equal 0, store.stats.to_h[:evictions].values.sum
    end
  end

  # The end of the last prompt goes with a conversation: to the store, to
  # another GPU, to disk and back.
  def test_where_the_reply_begins_is_kept_with_a_parked_conversation
    ids = text(5000)
    Dir.mktmpdir('citron-disk') do |dir|
      disk = -> { Citron::DiskTier.new(dir, max_mib: 8, ttl_hours: 1, fingerprint: 'm') }
      fake_caches(gpus: 2, slots: 1) do |(a, b), _, store|
        store.disk = disk.call
        warm(a, ids, 'K')
        a.instance_variable_get(:@prompt_ends)[0] = 4000
        warm(a, text(100), 'other')
        assert_equal 4000, store.entries.first.prompt_end
        assert_equal 1, store.persist(Float::INFINITY)
        assert_equal 'reply_resent_differently', warm(b, ids.first(4100)+text(500), 'K').cause
        assert_equal 4600, b.instance_variable_get(:@prompt_ends)[0]
      end
      fake_caches do |(cache), _, store|
        store.disk = disk.call
        o = warm(cache, ids.first(4100)+text(500), 'K')
        assert_equal ['disk', 'reply_resent_differently'], [o.path, o.cause]
      end
      # An entry that an earlier version wrote names no end.
      entry = Citron::PromptCache::Parked.new('K', ids, [], 0, nil, {}, 10, true, [1])
      assert disk.call.save(entry)
      file = Dir[File.join(dir, '*.meta')].first
      File.binwrite(file, Marshal.dump(Marshal.load(File.binread(file)).first(3)))
      assert_equal [ids.size, nil], disk.call.claim('K', 0, [1]) { 1 }.first.to_a.values_at(1, 9).then { |t, e| [t.size, e] }
    end
  end

  def test_the_text_around_a_miss
    fake_caches do |(cache), _, store|
      ids = text(5000)
      edit = ids.dup.tap { |list| list[3000] = -1 }
      warm(cache, ids, 'K')
      warm(cache, edit, 'K')
      assert_nil store.stats.texts
      store.stats.texts = Citron::CacheMiss::Texts.new
      warm(cache, ids, 'K')
      entry, = store.stats.texts.to_a
      assert_equal [ids[2976, 24], edit[3000, 24], ids[3000, 24]], entry.values_at(:before, :old, :new)
      assert_equal ['K', 'earlier_text_changed', 3000], entry.values_at(:key, :cause, :at)
      60.times { |i| store.stats.texts.add(i.to_s, 'none', nil, Citron::CacheMiss::History.new([1], 0), [2]) }
      assert_equal 50, store.stats.texts.to_a.size
      assert_equal '59', store.stats.texts.to_a.first[:key]
    end
  end

  # Explaining is no reason to fail a request, or the others' state with it.
  def test_an_explanation_that_fails_costs_nothing
    fake_caches do |(cache), _, _|
      first = text(5000)
      warm(cache, first, 'K')
      broken = Object.new
      def broken.at(*) = raise('no such message')
      o = nil
      _, log = capture_io { o = warm(cache, first.first(4500)+text(10), 'K', parts: broken) }
      assert_match(/could not explain a cache miss: no such message/, log)
      assert_equal ['diverged', nil, 4096], [o.reason, o.cause, cache.cached_tokens]
      refute_includes o.to_h.keys, :cache_cause
    end
  end

  # Prompt tokens computed although another slot had them, or was at it.
  def test_openings_that_another_slot_held_are_counted
    opening = text(24_000)
    counts = ->(store) { store.stats.to_h[:duplicate_opening_tokens].values_at('same_gpu_idle', 'same_gpu_busy', 'other_gpu') }
    fake_caches do |(cache), _, store|
      warm(cache, opening+text(3000), 'A')
      warm(cache, opening+text(3000), 'B')
      assert_equal [24_000, 0, 0], counts.(store)
      # Only what lies past where a request starts counts, and never what its
      # own history has.
      warm(cache, opening+(mine = text(3000)), 'B')
      assert_equal 22_528, cache.cached_tokens
      assert_equal [24_000+1472, 0, 0], counts.(store)
      warm(cache, opening+mine+[1], 'B')
      warm(cache, text(30_000), 'B')
      assert_equal [24_000+1472, 0, 0], counts.(store)
    end
    fake_caches(gpus: 2) do |(a, b), _, store|
      warm(a, opening+text(3000), 'A')
      warm(b, opening+text(3000), 'B')
      assert_equal [0, 0, 24_000], counts.(store)
      text = store.stats.prometheus
      assert_includes text, %(citron_prompt_cache_duplicate_opening_tokens_total{holder="other_gpu"} 24000\n)
      assert_includes text, %(citron_prompt_cache_lost_tokens_total{cause="evicted"} 0\n)
    end
    # One still reading the opening when the other starts.
    [1, 2].each do |gpus|
      fake_caches(gpus: gpus) do |caches, _, store|
        other = Fiber.new { warm(caches.last, opening+text(3000), 'A', pause: -> { Fiber.yield }) }
        other.resume
        warm(caches.first, opening+text(3000), 'B')
        assert_equal gpus == 1 ? [0, 24_000, 0] : [0, 0, 24_000], counts.(store)
        other.resume while other.alive?
        assert_empty caches.last.running
      end
    end
  end
end
