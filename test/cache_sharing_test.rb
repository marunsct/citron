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
        points = [8192, 16_384].to_h { |n| [n, [[[FakeGpu.stamp(tokens.first(n))], nil], nil]] }
        store.add(Citron::PromptCache::Parked.new("other#{i}", tokens, tokens.dup, 0, nil, points, 1, false,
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

  # A stage's conversation of 60K tokens is parked when a subagent of the
  # same key starts, sharing only the opening with it.
  def test_a_new_agent_leaves_its_siblings_parked_history_alone
    opening = text(24_000)
    stage, subagent = opening+text(36_000), opening+text(3000)
    [0, 8].each do |pins|
      fake_caches(slots: 2, pins: pins) do |(cache), (gpu), store|
        warm(cache, stage, 'stage')
        crowd_out(cache)
        assert_equal [['stage', 59_999]], parked(store)
        o = warm(cache, subagent, 'stage')
        assert_equal ['shared', 'diverged', 24_000, 16_384], o.to_a.first(4)
        assert_includes parked(store), ['stage', 59_999]
        assert_equal 1, store.stats.to_h[:branches]
        crowd_out(cache)
        before = gpu.prefilled
        o = warm(cache, stage+[1, 2, 3], 'stage')
        assert_equal ['parked', 'hit'], [o.path, o.reason]
        assert_equal 3, gpu.prefilled-before
        # The subagent's history is whole too.
        assert_equal 'hit', warm(cache, subagent+[4], 'stage').reason
      end
    end
  end

  # The opening is most of the stage's history: what would be lost is less
  # than half, but still 16K tokens.
  def test_a_sibling_that_shares_most_of_a_history_leaves_it_too
    opening = text(24_000)
    stage = opening+text(16_000)
    fake_caches(slots: 2) do |(cache), (gpu), _|
      warm(cache, stage, 'stage')
      crowd_out(cache)
      assert_equal 'shared', warm(cache, opening+text(3000), 'stage').path
      before = gpu.prefilled
      warm(cache, stage+[1, 2, 3], 'stage')
      assert_equal 3, gpu.prefilled-before
      # A rewrite near the end goes on with the entry instead.
      crowd_out(cache)
      assert_equal 'parked', warm(cache, stage.first(37_000)+text(500), 'stage').path
    end
  end

  def test_siblings_are_protected_without_sharing_across_keys
    opening = text(24_000)
    fake_caches(slots: 2, share: false) do |(cache), _, store|
      warm(cache, opening+text(36_000), 'stage')
      crowd_out(cache)
      assert_equal 'none', warm(cache, opening+text(3000), 'other').path
      crowd_out(cache)
      assert_equal 'shared', warm(cache, opening+text(3000), 'stage').path
      assert_includes parked(store), ['stage', 59_999]
    end
  end

  def test_without_protection_the_opening_is_taken_out_of_the_store
    opening = text(24_000)
    fake_caches(slots: 2, protect: false) do |(cache), _, store|
      warm(cache, opening+text(36_000), 'stage')
      crowd_out(cache)
      o = warm(cache, opening+text(3000), 'stage')
      assert_equal ['parked', 'diverged', 24_000, 16_384], o.to_a.first(4)
      refute(parked(store).any? { |key, _| key == 'stage' })
    end
  end

  # The reply that decoding leaves behind the prompt in the live slot.
  def answer(gpu, ids, reply)
    gpu.instance_variable_get(:@regions)[0].each { |rows| rows.replace(ids+reply) }
  end

  # An agent whose reasoning is long and not sent back: its next turn shares
  # all of the last prompt and none of the reply. That history is its own, and
  # no copy of it stays behind.
  def test_a_long_reply_that_is_not_sent_back_leaves_no_stale_history
    # Shares less than half of the history, or more.
    [[6000, 9000], [40_000, 12_000]].each do |size, reply|
      [nil, 2048].each do |grid|
        [:parked, :slot, :disk].each do |held|
          Dir.mktmpdir('citron-disk') do |dir|
            fake_caches(slots: 2, stable: grid) do |(cache), (gpu), store|
              ids = text(size)
              4.times do
                warm(cache, ids, 'agent')
                answer(gpu, ids, text(reply))
                crowd_out(cache) unless held == :slot
                if held == :disk
                  store.disk ||= Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm')
                  mine = store.entries.find { |entry| entry.key == 'agent' }
                  store.disk.save(mine)
                  store.entries.delete(mine)
                end
                ids += text(1500)
                before = gpu.prefilled
                o = warm(cache, ids, 'agent')
                assert_equal({parked: 'parked', slot: 'live', disk: 'disk'}[held], o.path)
                # What is new, and what no checkpoint covers.
                assert_operator gpu.prefilled-before, :<=, 1500+(grid || 0)
              end
              histories = store.entries.count { |entry| entry.key == 'agent' }+cache.residents.count { |r| r.key == 'agent' }
              assert_equal [1, 0], [histories, store.disk ? store.disk.size : 0]
              assert_equal 0, store.stats.to_h[:branches]
            end
          end
        end
      end
    end
  end

  # A harness that cuts the end off a conversation, or sums up its old turns,
  # goes on with it: what it shares holds replies, which no other agent's does.
  def test_a_shortened_conversation_leaves_no_stale_history
    mark = -9
    turn = -> { [mark, *text(4000)] }
    parts = ->(turns) { Citron::CacheMiss::Parts.new(mark, Array.new(turns) { |i| {'role'=>i.even? ? 'user' : 'assistant'} }) { '' } }
    [[12, 4], [4, 10]].each do |keep, more|
      fake_caches(slots: 1, sessions: 8) do |(cache), _, store|
        # Message 0 is the template's.
        turns = Array.new(16) { turn.call }
        4.times do |i|
          warm(cache, turns.flatten, 'agent', parts: parts.(turns.size-1))
          warm(cache, text(3000), "other#{i}")
          turns = turns.first(keep)+Array.new(more) { turn.call }
          assert_equal 'parked', warm(cache, turns.flatten, 'agent', parts: parts.(turns.size-1)).path
        end
        assert_empty(store.entries.select { |entry| entry.key == 'agent' })
        # Another agent with the same instructions shares no reply.
        warm(cache, text(3000), 'last')
        warm(cache, turns.first(2).flatten+turn.call, 'agent', parts: parts.(2))
        assert_equal([turns.sum(&:size)-1], store.entries.select { |entry| entry.key == 'agent' }.map { |entry| entry.tokens.size })
      end
    end
  end

  # Five agents of one key that share an opening: the store keeps four
  # histories, and each agent that still has one gets it back whole.
  def test_five_agents_of_one_key
    opening = text(24_000)
    agents = Array.new(5) { opening+text(30_000) }
    fake_caches(gpus: 2, slots: 2, pins: 8) do |caches, _, store|
      agents.each { |ids| warm(caches[0], ids, 'stage') }
      2.times { crowd_out(caches[0]) }
      assert_equal 4, parked(store).count { |key, _| key == 'stage' }
      assert_equal 1, store.stats.to_h[:evictions]['replaced']
      agents.drop(1).each do |ids|
        o = warm(caches[1], ids+[7], 'stage')
        assert_equal ['parked', 'hit'], [o.path, o.reason]
      end
      # The first lost its place; the opening still serves it.
      o = warm(caches[1], agents[0]+[7], 'stage')
      assert_includes %w[shared pin], o.path
      assert_operator caches[1].cached_tokens, :>=, 16_384
    end
  end

  # Without keys, a conversation that a request shares little of is parked and
  # one it goes on with is not, whatever else the store holds.
  def test_an_unkeyed_conversation_is_parked_only_when_another_starts
    live = text(2500)
    fake_caches(slots: 1, stable: 2048) do |(cache), _, store|
      other = live.first(1000)+text(500)
      warm(cache, other+text(30), 'E')
      warm(cache, live)
      assert_equal 1, store.size
      # Shares 1500 tokens with E, but none of its checkpoints.
      warm(cache, other+text(900))
      assert_equal [1529, 2499], store.entries.map { |e| e.tokens.size }
    end
    fake_caches(slots: 1, stable: 2048) do |(cache), _, store|
      %w[E F].each { |key| warm(cache, live.first(1100)+text(3000), key) }
      warm(cache, live)
      warm(cache, live+text(1500))
      assert_equal %w[E F], store.entries.map(&:key)
    end
  end

  # A client that says a conversation is finished: its histories go, plain
  # and looped, parked, copied and on disk.
  def test_a_released_key_gives_its_room_back
    Dir.mktmpdir('citron-disk') do |dir|
      fake_caches(gpus: 2, slots: 2, sync: true) do |(a, b), _, store|
        store.disk = Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm')
        done, going = text(9000), text(9000)
        warm(a, done, 'done')
        crowd_out(a)
        store.disk.save(store.entries.first)
        warm(b, done.first(8000), 'done')
        nil while b.sync_step
        warm(b, going, 'going')
        crowd_out(b) # Parks both; nothing of b's is copied yet.
        warm(b, done, 'done')
        nil while b.sync_step
        assert_operator store.shadow_bytes, :>, 0
        held = store.held_bytes
        freed = store.release(['done', "done\0loop3"])
        assert_equal held-store.held_bytes, freed[:bytes]
        assert_operator freed[:released], :>=, 1
        refute_includes store.entries.map(&:key), 'done'
        assert_includes store.entries.map(&:key), 'going'
        assert_equal 0, store.disk.size
        assert store.released?('done')
        # Its slot is taken first, although another was used longer ago, and
        # nothing of it is copied or parked.
        warm(b, text(3000), 'next')
        refute_includes b.residents.map(&:key), 'done'
        refute_includes store.entries.map(&:key), 'done'
        # A wrong hint costs one miss.
        assert_equal 0, warm(b, done, 'done').then { b.cached_tokens }
        refute store.released?('done')
        crowd_out(b)
        assert_includes store.entries.map(&:key), 'done'
        assert_equal 'hit', warm(a, done+[1], 'done').reason
      end
    end
  end

  def test_a_released_conversation_still_serves_a_request_for_it
    fake_caches(gpus: 2) do |(a, b), _, store|
      mine = text(5000)
      warm(a, mine, 'K')
      store.release(['K'])
      assert_equal 'hit', warm(a, mine+[1], 'K').reason
      store.release(['K'])
      # Even one that another GPU is to serve.
      slot = a.residents.find { |r| r.key == 'K' }
      assert a.move_out(slot.slot, 'K', slot.size)
      assert_equal 'hit', warm(b, mine+[1, 2], 'K').reason
      5000.times { |i| store.release([i.to_s]) }
      assert_equal 4096, store.instance_variable_get(:@released_keys).size
    end
  end

  def test_released_residents_are_not_written_to_disk
    Dir.mktmpdir('citron-disk') do |dir|
      disk = Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm')
      fake_caches do |(cache), _, store|
        %w[A B].each { |key| warm(cache, text(3000), key) }
        store.release(['A'])
        assert_equal 1, cache.persist_residents(disk, Float::INFINITY)
      end
    end
  end

  # A harness reads the opening its agents will share, pins it, and starts
  # them: on any GPU, all at once, under any key.
  def test_an_opening_pinned_on_request_serves_a_fan_out
    opening = text(24_100)
    [nil, 2048].each do |grid|
      fake_caches(gpus: 2, slots: 4, pins: 2, stable: grid) do |caches, gpus, store|
        position = grid ? 22_528 : 24_100
        # The prompt ends in the reply's opening, which the agents replace.
        2.times do
          o = warm(caches[0], opening+[7, 8, 9], 'warm', pin: 24_100)
          assert_equal position, o.pinned
          assert_equal position, o.to_h[:cache_pinned_tokens]
          assert_equal [position], store.pins.map { |pin| pin.tokens.size }
        end
        assert_equal position, gpus[0].prefilled # Once.
        agents = Array.new(8) { opening+text(3000) }
        fibers = agents.each_with_index.map do |ids, i|
          Fiber.new { warm(caches[i % 2], ids, "agent#{i}", pause: -> { Fiber.yield }) }
        end
        fibers.each(&:resume) while fibers.tap { |list| list.select!(&:alive?) }.any?
        ideal = position+8*(opening.size-position+2999)
        assert_equal ideal, gpus.sum(&:prefilled)
        assert_equal 8, store.stats.to_h[:pin_restores]
      end
    end
  end

  # The stage that starts the agents is itself in a slot, or parked, and
  # gives its key with the pin.
  def test_pinning_an_opening_cuts_no_conversation
    opening = text(20_480)
    stage = opening+text(10_000)
    ['K', nil].each do |key|
      [nil, 512].each do |grid|
        [{slots: 1}, {slots: 4}].each do |slots|
          [8, 0].product([false, true]) do |pins, crowd|
            fake_caches(pins: pins, stable: grid, **slots) do |(cache), (gpu), store|
              warm(cache, stage, key)
              slots[:slots].times { |i| warm(cache, text(1000), "crowd#{i}") } if crowd
              before = gpu.prefilled
              o = warm(cache, opening+[1, 2, 3], key, pin: 20_480)
              assert_equal pins.zero? ? 0 : 20_480, o.pinned
              # It read the opening once more at most, if no checkpoint was there.
              assert_operator gpu.prefilled-before, :<=, 20_482
              before = gpu.prefilled
              o = warm(cache, stage+text(50), key)
              # The tokens past the last grid point are always read again.
              assert_operator gpu.prefilled-before, :<=, 50+(grid || 0), [key, grid, slots, pins, crowd].inspect
              assert_equal 0, o.lost
            end
          end
        end
      end
    end
  end

  # Nor does one that is to read everything again.
  def test_pinning_without_reuse_cuts_no_conversation_either
    stage = text(9000)
    fake_caches(slots: 1, pins: 2) do |(cache), (gpu), _|
      warm(cache, stage)
      cache.generate(stage.first(4000), 0, sampling: Citron::Sampling.new, seed: 1, reuse: false, pin: 3000)
      before = gpu.prefilled
      assert_equal 'hit', warm(cache, stage+[1]).reason
      assert_equal 1, gpu.prefilled-before
    end
  end

  # A conversation already holds the opening, in its slot or parked.
  def test_a_cached_opening_is_pinned_without_reading_it_again
    opening = text(24_576)
    [nil, 2048].each do |grid|
      [false, true].each do |crowd|
        fake_caches(slots: 2, pins: 2, stable: grid) do |(cache), (gpu), store|
          warm(cache, opening+text(50), 'K')
          crowd_out(cache) if crowd
          before = gpu.prefilled
          assert_equal 24_576, warm(cache, opening+[7], 'K', pin: 24_576).pinned
          assert_equal before, gpu.prefilled
          assert_equal [24_576], store.pins.map { |pin| pin.tokens.size }
        end
      end
    end
  end

  def test_what_cannot_be_pinned_is_read_as_usual
    ids = text(5000)
    fake_caches do |(cache), (gpu), _| # No room for pins.
      assert_equal 0, warm(cache, ids, 'K', pin: 4000).pinned
      assert_equal 4999, gpu.tokens.size
    end
    fake_caches(pins: 2) do |(cache), (gpu), store|
      assert_equal 0, warm(cache, ids, 'K', pin: 900).pinned # Too short.
      picture = ids.dup.tap { |list| list[10] = -3 }
      assert_equal 0, warm(cache, picture, 'P', pin: 4000).pinned
      assert_equal 4999, gpu.tokens.size
      assert_nil warm(cache, ids+[1], 'K').pinned
      assert_empty store.pins
    end
    fake_caches(pins: 2, state: 60*1024**2, store: fake_store(ram_mib: 200)) do |(cache), _, store|
      assert_equal 0, warm(cache, ids, 'K', pin: 4000).pinned # Over a quarter of the cache.
      assert_empty store.pins
    end
  end

  # Another GPU makes room (--cache-park-thin) at the very moment a sibling's
  # history comes from disk.
  def test_an_opening_from_disk_survives_the_thinning_of_its_entry
    opening = text(24_000)
    Dir.mktmpdir('citron-disk') do |dir|
      fake_caches(slots: 1) do |(cache), _, store|
        store.disk = Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm')
        warm(cache, opening+text(36_000), 'stage')
        cache.persist_residents(store.disk, Float::INFINITY)
        store.define_singleton_method(:add) { |entry| super(entry).tap { entry.checkpoints = {} } }
        cache.send(:empty_slot, 0)
        assert_equal ['disk', 16_384], warm(cache, opening+text(3000), 'stage').then { |o| [o.path, cache.cached_tokens] }
      end
    end
  end

  # After a restart both agents' histories are on disk. The one that comes
  # back first must not use up the other's.
  def test_a_new_agent_leaves_its_siblings_history_on_disk_alone
    opening = text(24_000)
    stage = opening+text(36_000)
    [true, false].each do |protect|
      Dir.mktmpdir('citron-disk') do |dir|
        disk = -> { Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'm') }
        fake_caches do |(cache), _, store|
          store.disk = disk.call
          warm(cache, stage, 'stage')
          assert_equal 1, cache.persist_residents(store.disk, Process.clock_gettime(Process::CLOCK_MONOTONIC)+30)
        end
        fake_caches(slots: 1, protect: protect) do |(cache), (gpu), store|
          store.disk = disk.call
          o = warm(cache, opening+text(3000), 'stage')
          assert_equal ['disk', 'diverged', 24_000, 16_384], o.to_a.first(4)
          before = gpu.prefilled
          warm(cache, stage+[1, 2, 3], 'stage')
          protect ? assert_equal(3, gpu.prefilled-before) : assert_operator(gpu.prefilled-before, :>, 30_000)
          assert_equal 1, store.stats.to_h[:disk_restores]
        end
      end
    end
  end
end
