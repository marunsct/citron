require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require 'tempfile'
require_relative '../lib/citron/replica'
require_relative '../lib/citron/router'
require_relative '../lib/citron/slot_scheduler'

# Two prompt caches (two GPUs' replicas) that share one session store: a
# conversation parked by one resumes on the other without prefilling.
class SharedStoreTest < Minitest::Test
  # Device regions hold [tokens, attention rows]; region 0 is live.
  class Target
    attr_reader :swaps, :seen, :downloads, :appends, :snapshots
    attr_accessor :sampling
    def initialize(slots)
      @seen = []
      @downloads, @appends, @snapshots = [], [], 0
      @regions = Array.new(slots) { [[],[]] }
      @swaps = []
    end
    def tokens = @regions[0][0]
    def position = tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(into: nil)
      @snapshots += 1
      position
    end
    def slot_tokens(region) = @regions[region][0]
    def append_kv(from, to, kv)
      raise 'copy does not end at from' unless kv.size == from
      @appends << [from, to]
      kv.concat(@regions[0][1][from...to])
    end
    def truncate_kv(kv, n) = kv.slice!(n..)
    def swap_slot(region)
      @swaps << region
      @regions[0], @regions[region] = @regions[region], @regions[0]
    end
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      tokens.slice!(n..)
      raise 'wrong attention rows' unless @regions[0][1].first(n) == tokens
    end
    def prefill(ids)
      @seen << [ids.first, sampling]
      n = position
      @regions[0][1][n,ids.size] = ids
      tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      if stored_tokens
        @regions[0][1] = data.first(n)
      else
        @downloads << n
        data.concat(@regions[0][1].first(n))
      end
    end
  end

  def with_caches(slots: 2, store: Citron::SessionStore.new, sync: false, pins: 0, share: true)
    targets = [Target.new(slots), Target.new(slots)]
    queue = targets.dup
    caches = Array.new(2) { Citron::PromptCache.new(nil,nil,32768,slots:slots,sessions:8,store:store,sync:sync,pins:pins,share:share) }
    open = ->(*, slots:, **, &ready) { ready.call(queue.shift) }
    Citron::Qwen4Verifier.stub(:open, open) do
      caches.each { |c| c.prepare(nil, [0]) } # Bind in a known order: cache i gets target i.
      yield caches, targets, store
    end
  ensure
    caches&.each(&:close)
    store.close
  end

  def warm(cache, ids, key = nil)
    cache.generate(ids,0,sampling:Citron::Sampling.new,seed:1,reuse:true,key:key)
    cache.cached_tokens
  end

  def test_keyed_conversation_parked_on_one_gpu_resumes_on_the_other
    with_caches(slots: 1) do |(a, b), _, store|
      convo = (1..300).to_a
      assert_equal 0, warm(a, convo, 'K')
      assert_equal 0, warm(a, [9]*50, 'other') # Takes A's only slot and parks K.
      assert_equal ['K'], store.entries.map(&:key)
      assert_equal convo.size-1, warm(b, convo+[7], 'K')
      assert_empty store.entries.select { |e| e.key == 'K' }
    end
  end

  def test_release_moves_an_idle_resident_conversation
    with_caches do |(a, b), (ta, _), store|
      convo = (1..300).to_a
      warm(a, convo, 'K')
      resident = a.residents.find { |r| r.key == 'K' }
      assert_equal [299, false], [resident.size, resident.busy] # The last prompt token is not prefilled yet.
      assert_equal 299/Citron::PromptCache::CHAIN_BLOCK, resident.chain.size
      refute a.move_out(resident.slot, 'K', 298) # Not the conversation the router saw.
      assert a.move_out(resident.slot, 'K', 299)
      assert_equal ['K'], store.entries.map(&:key)
      assert_equal [1, 1], store.stats.to_h.values_at(:moves, :parks)
      assert_empty ta.tokens
      assert_nil a.residents.find { |r| r.key == 'K' }
      assert_equal convo.size-1, warm(b, convo+[7], 'K')
      assert_equal 'K', b.residents.find { |r| r.size == 300 }.key
    end
  end

  def sync_all(cache)
    n = 0
    n += 1 while cache.sync_step
    n
  end

  def test_background_copy_leaves_a_move_only_the_state_to_copy
    with_caches(sync: true) do |(a, b), (ta, _), store|
      convo = (1..10_000).to_a
      warm(a, convo, 'K')
      # As after a request that decoded: no checkpoint at the end.
      a.instance_variable_get(:@checkpoints).delete(9999)
      slot = a.residents.find { |r| r.key == 'K' }.slot
      refute a.synced?(slot)
      assert_equal 3, sync_all(a) # 9999 tokens in chunks of 4096.
      assert a.synced?(slot)
      assert_equal [[0, 4096], [4096, 8192], [8192, 9999]], ta.appends
      assert_empty store.entries
      assert_operator store.shadow_bytes, :>, 0
      snapshots = ta.snapshots
      assert_equal 9999, a.move_out(slot, 'K', 9999)
      assert_empty ta.downloads # No KV left the GPU for the move.
      assert_equal snapshots+1, ta.snapshots # The state did.
      assert_equal 0, store.shadow_bytes
      assert_equal convo.size-1, warm(b, convo+[7], 'K')
    end
  end

  def test_background_copy_skips_short_conversations
    with_caches(sync: true) do |(a, _), (ta, _), store|
      warm(a, (1..4000).to_a, 'K')
      refute a.sync_step
      assert_empty ta.appends
      assert_equal 0, store.shadow_bytes
    end
  end

  def test_background_copy_catches_up_with_new_and_rewritten_rows
    with_caches(slots: 1, sync: true) do |(a, b), (ta, _), store|
      convo = (1..5000).to_a
      warm(a, convo, 'K')
      sync_all(a)
      warm(a, convo + (1..100).to_a, 'K') # Appends 101 rows.
      ta.appends.clear
      sync_all(a)
      assert_equal [[4999, 5099]], ta.appends # The last prompt token is not prefilled.
      # A different continuation rewinds to the last checkpoint at or
      # before where it differs: the copy is cut back there, never mixed.
      changed = convo.first(4500) + [8]*600
      kept = warm(a, changed, 'K')
      assert_operator kept, :<=, 4500
      ta.appends.clear
      assert_equal 0, warm(a, [9]*20, 'other') # Parks K from its copy.
      assert_empty ta.downloads
      assert_equal [[kept, 5099]], ta.appends
      assert_equal ['K'], store.entries.map(&:key)
      assert_equal 5099, warm(b, changed + [1], 'K')
    end
  end

  def test_background_copy_stops_when_the_store_is_full
    store = Citron::SessionStore.new(ram_mib: 1)
    with_caches(sync: true, store: store) do |(a, _), (ta, _), _|
      warm(a, (1..200_000).to_a.map { |i| i % 5000 }, 'K') # 1.6 MB of rows: more than the store.
      steps = sync_all(a)
      assert_operator steps, :<, 49
      refute a.synced?(a.residents.find { |r| r.key == 'K' }.slot)
      refute a.sync_step # Stays stopped until the slot changes.
    end
  end

  def test_slot_scheduler_runs_idle_work_between_requests
    calls = Queue.new
    left = 3
    scheduler = Citron::SlotScheduler.new(1, idle: -> { calls << :idle; (left -= 1).positive? })
    sleep 0.05 until calls.size >= 3
    sleep 0.05
    assert_equal 3, calls.size # Stops once it returns false ...
    left = 2
    scheduler.run(nil, ->(_pause, _out) { calls << :request; nil })
    sleep 0.05 until calls.size >= 6
    assert_equal %i[idle idle idle request idle idle], Array.new(calls.size) { calls.pop } # ... until a request ran.
  ensure
    scheduler&.close
  end

  def test_an_opening_two_conversations_share_is_pinned_for_any_gpu
    # Only the pins every SPACING tokens: no pin where the two part.
    with_caches(pins: 2, share: false) do |(a, b), (ta, tb), store|
      opening = (1..9000).to_a
      assert_equal 0, warm(a, opening + [1]*50, 'A')
      assert_empty store.pins # Seen once.
      assert_equal 0, warm(a, opening + [2]*50, 'B')
      assert_equal [8192], store.pins.map { |pin| pin.tokens.size }
      # A third conversation on the other GPU starts from the pin, which stays.
      assert_equal 8192, warm(b, opening + [3]*50, 'C')
      assert_equal opening + [3]*49, tb.tokens
      assert_equal 1, store.pins.size
      # Unkeyed too, and it continues exactly: rolling back to the pin works.
      assert_equal 8192, warm(a, opening + [4]*50)
      assert_equal 8192, warm(a, opening + [4]*10 + [5]*20)
      # A conversation that holds more of its own does not take the pin.
      assert_equal 9049, warm(b, opening + [3]*50 + [6], 'C')
    end
  end

  def test_the_same_conversation_prefilled_again_is_not_pinned
    with_caches(slots: 1, pins: 2) do |(a, _), _, store|
      convo = (1..9000).to_a + [1]*50
      warm(a, convo, 'A')
      warm(a, [7]*20, 'other') # Parks A ...
      store.entries.clear # ... and loses it.
      assert_equal 0, warm(a, convo, 'A')
      assert_empty store.pins
    end
  end

  def test_pins_are_off_by_default
    with_caches do |(a, b), _, store|
      opening = (1..9000).to_a
      warm(a, opening + [1]*50, 'A')
      warm(a, opening + [2]*50, 'B')
      assert_empty store.pins
      assert_equal 0, warm(b, opening + [3]*50, 'C')
    end
  end

  def test_unkeyed_conversation_moves_by_prefix
    with_caches do |(a, b), _, store|
      convo = (1..300).to_a
      warm(a, convo)
      resident = a.residents.find { |r| r.size == 299 }
      assert_nil resident.key
      assert a.move_out(resident.slot, nil, 299)
      assert_equal convo.size-1, warm(b, convo+[7])
      assert_empty store.entries
    end
  end

  def test_router_keeps_a_conversation_home_unless_home_is_much_busier
    with_caches do |(a, b), _, _|
      warm(a, (1..300).to_a, 'K')
      warm(a, (1..200).to_a) # Unkeyed, in A's other slot.
      replicas = [a, b].each_with_index.map { |c, i| Citron::Replica.new(i, c, Citron::SlotScheduler.new(2), gpu_index: i) }
      router = Citron::Router.new(replicas)
      keyed = Citron::Router::Request.new('K', nil, true)
      assert_equal [0, nil], router.plan([[0, 0], [1, 0]], keyed).to_a.first(2)
      assert_equal [0, nil], router.plan([[0, 1], [1, 0]], keyed).to_a.first(2)
      plan = router.plan([[0, 2], [1, 0]], keyed)
      assert_equal [1, 0, 'K', 299], [plan.replica, plan.move_from, plan.key, plan.size]
      # No free slot at home: it cannot be idle there, so no move.
      assert_equal [1, nil], router.plan([[1, 0]], keyed).to_a.first(2)
      # cache_prompt: false never routes by cache.
      assert_equal [1, nil], router.plan([[0, 1], [1, 0]], Citron::Router::Request.new('K', nil, false)).to_a.first(2)
      # Unkeyed: found by prefix, needing at least half of the resident tokens.
      prefix = ->(ids) { Citron::Router::Request.new(nil, Citron::PromptCache.chain(ids), true) }
      assert_equal 0, router.plan([[0, 1], [1, 0]], prefix.((1..200).to_a + [5]*10)).replica
      assert_equal 1, router.plan([[0, 1], [1, 0]], prefix.((1..64).to_a + [5]*400)).replica
      assert_equal 1, router.plan([[0, 1], [1, 0]], prefix.([5]*300)).replica
    ensure
      replicas&.each { |r| r.slot_scheduler.close }
    end
  end

  # A fan-out: a second request of a conversation arrives while the first one
  # runs in its slot. That GPU has nothing for it that the idle one lacks.
  def test_router_sees_a_slot_as_busy_from_the_start_of_its_request
    with_caches(slots: 4) do |(a, b), _, _|
      convo = (1..9000).to_a
      warm(a, convo, 'K')
      replicas = [a, b].each_with_index.map { |c, i| Citron::Replica.new(i, c, nil, gpu_index: i) }
      router = Citron::Router.new(replicas)
      sibling = Citron::Router::Request.new('K', Citron::PromptCache.chain(convo + [5]), true, 1)
      seen = nil
      pause = lambda do |*|
        seen ||= [a.residents.find { |r| r.key == 'K' }.busy, a.busy_slots, router.plan([[0, 1], [1, 0]], sibling).to_a.first(2)]
      end
      a.generate(convo + (1..9000).to_a, 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: 'K', pause: pause)
      assert_equal [true, 1, [1, nil]], seen
      refute a.residents.find { |r| r.key == 'K' }.busy
      assert_equal 0, router.plan([[0, 1], [1, 0]], sibling).replica
    end
  end

  # The budget is what the store holds plus what the host can spare above
  # its floor (a tenth of its memory, at least 4 GiB), up to the limit.
  def test_budget_follows_the_memory_the_host_can_spare
    Tempfile.create('meminfo') do |info|
      gib, mib = 1024**3, 1024**2
      host = lambda do |available|
        File.write(info.path, "MemTotal: #{16*gib/1024} kB\nMemAvailable: #{available/1024} kB\n")
      end
      host.(30*gib)
      store = Citron::SessionStore.new(ram_mib: 1, max_mib: 3, meminfo: info.path)
      assert_equal 3*mib, store.budget
      entry = ->(key) { Citron::PromptCache::Parked.new(key, [1], [], nil, nil, {}, mib, false, nil) }
      %w[a b c].each { |k| store.add(entry.(k)) }
      store.trim(10, 0, nil)
      assert_equal %w[a b c], store.entries.map(&:key)
      # The host has only 2 MiB above its 4 GiB floor (16 GiB / 10 is less):
      # the 3 MiB the store holds count as spare too, but the limit caps it.
      host.(4*gib + 2*mib)
      store.instance_variable_set(:@read_at, nil)
      assert_equal 3*mib, store.budget
      # Something else took memory: 1 MiB short of the floor. The store
      # gives up the difference, below its 1 MiB size if need be.
      host.(4*gib - mib)
      store.instance_variable_set(:@read_at, nil)
      assert_equal 2*mib, store.budget
      store.trim(10, 0, nil)
      assert_equal %w[b c], store.entries.map(&:key) # Oldest first.
      host.(gib)
      store.instance_variable_set(:@read_at, nil)
      assert_equal 0, store.budget
      store.trim(10, 0, nil)
      assert_empty store.entries
      store.close
    end
  end

  def test_the_floor_is_a_tenth_of_a_large_host
    Tempfile.create('meminfo') do |info|
      gib = 1024**3
      File.write(info.path, "MemTotal: #{96*gib/1024} kB\nMemAvailable: #{20*gib/1024} kB\n")
      store = Citron::SessionStore.new(ram_mib: 1024, max_mib: 40*1024, meminfo: info.path)
      # 20 GiB available, 9.6 GiB kept free: 10.4 GiB for an empty store.
      assert_in_delta 10.4*gib, store.budget, 1024**2
      assert_in_delta 9.6*gib, store.occupancy[:host_floor_bytes], 1024**2
      store.close
    end
  end

  # Between requests the watcher trims the store when the host runs short,
  # says so once, and hands the freed memory back.
  def test_watcher_trims_when_the_host_runs_short
    Tempfile.create('meminfo') do |info|
      gib, mib = 1024**3, 1024**2
      File.write(info.path, "MemTotal: #{16*gib/1024} kB\nMemAvailable: #{30*gib/1024} kB\n")
      store = Citron::SessionStore.new(ram_mib: 4, max_mib: 4, meminfo: info.path)
      %w[a b c].each { |k| store.add(Citron::PromptCache::Parked.new(k, [1], [], nil, nil, {}, mib, false, nil)) }
      stderr, $stderr = $stderr, StringIO.new
      begin
        assert_equal 0, store.relieve
        File.write(info.path, "MemTotal: #{16*gib/1024} kB\nMemAvailable: #{(4*gib - 2*mib)/1024} kB\n")
        store.instance_variable_set(:@read_at, nil)
        store.watch(0.01)
        deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 3
        sleep 0.01 until store.size == 1 || Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        assert_equal %w[c], store.entries.map(&:key)
        assert_match(/host memory is low; prompt cache trimmed/, $stderr.string)
        assert_equal 2*mib, store.instance_variable_get(:@released)
        assert_equal 2*mib, store.instance_variable_get(:@returned)
        assert_equal 2, store.stats.to_h[:evictions]['bytes']
      ensure
        store.close
        $stderr = stderr
      end
    end
  end

  def test_metrics_show_the_process_and_host_memory
    store = Citron::SessionStore.new
    occupancy = store.occupancy
    assert_operator occupancy[:process_anon_bytes], :>, 0
    assert_operator occupancy[:host_available_bytes], :>, 0
    text = store.stats.prometheus(occupancy)
    assert_match(/^citron_process_anon_bytes \d+$/, text)
    assert_match(/^citron_host_memory_available_bytes \d+$/, text)
    store.close
  end

  def test_claim_hands_an_entry_to_one_owner_and_checks_its_layout
    store = Citron::SessionStore.new
    entry = Citron::PromptCache::Parked.new('K', [1,2,3], [], nil, nil, {}, 10, false, [16, 64])
    store.add(entry)
    assert_nil store.claim('K', 0, [32, 64]) { 3 }
    assert_nil store.claim('K', 3, [16, 64]) { 3 } # Not better than what the caller has.
    assert_equal [entry, 3], store.claim('K', 0, [16, 64]) { 3 }
    assert_nil store.claim('K', 0, [16, 64]) { 3 }
    store.close
  end
  class SessionTarget
    attr_reader :tokens
    attr_writer :sampling
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = n*8
    def snapshot(into: nil) = [[[position,@tokens.sum].pack('Q2')],@tokens.last]

    def prefill(ids)
      pos = position
      @rows[pos,ids.size] = ids
      @tokens.concat(ids)
      yield pos,ids.size
    end

    def rewind(n,saved)
      @tokens.slice!(n..)
      raise 'wrong KV' unless @tokens == @rows.first(n)
      raise 'wrong checkpoint' unless n.zero? || saved == snapshot
    end

    def transfer_kv(n,io,stored_tokens=nil)
      raise 'unexpected named file' if File.exist?(io.path)
      if stored_tokens
        raise 'wrong size' unless io.size == kv_bytes(stored_tokens)
        @rows = io.pread(kv_bytes(n),0).unpack('Q*')
      else
        io.pwrite(@rows.first(n).pack('Q*'),0)
      end
    end
  end

  def test_file_backed_store_resumes_on_the_other_gpu
    store = Citron::SessionStore.new(storage: :file)
    caches = Array.new(2) do
      c = Citron::PromptCache.new(nil,nil,1 << 20,sessions:4,store:store)
      c.instance_variable_set(:@target,SessionTarget.new)
      c.define_singleton_method(:bind) { |*| }
      c
    end
    a, b = caches
    convo = (1..9000).to_a # Crosses a checkpoint spacing, so A spills checkpoints too.
    assert_equal 0, warm(a, convo, 'K')
    assert_equal 0, warm(a, [5]*20, 'other')
    assert_equal ['K'], store.entries.map(&:key)
    assert_equal convo.size-1, warm(b, convo+[1], 'K')
    # Rolling back to the checkpoint A saved at 8192 also works on B.
    assert_equal 8192, warm(b, convo.first(8200)+[2,3], 'K')
  ensure
    caches&.each(&:close)
    store&.close
  end
  def test_a_new_key_copies_another_keys_opening_and_leaves_it_parked
    with_caches(slots: 1) do |(a, b), (_, tb), store|
      opening = (1..5000).to_a
      assert_equal 0, warm(a, opening + [1]*50, 'A')
      assert_equal 0, warm(a, [9]*50, 'X') # Parks A.
      # B shares A's first 5000 tokens; A's last checkpoint within them is at 4096.
      assert_equal 4096, warm(b, opening + [2]*50, 'B')
      assert_equal opening + [2]*49, tb.tokens
      assert_equal 'shared', b.outcome.path
      assert_equal 1, store.stats.to_h[:shared_restores]
      # A stays parked and resumes whole.
      assert_includes store.entries.map(&:key), 'A'
      assert_equal 5049, warm(a, opening + [1]*50 + [3], 'A')
      # Too little to gain: a conversation that shares less than SHARE_MIN tokens prefills.
      assert_equal 0, warm(b, opening.first(900) + [4]*50, 'C')
    end
    with_caches(slots: 1, share: false) do |(a, b), _, _|
      opening = (1..5000).to_a
      warm(a, opening + [1]*50, 'A')
      warm(a, [9]*50, 'X')
      assert_equal 0, warm(b, opening + [2]*50, 'B')
    end
  end

  def test_where_two_keys_part_the_opening_is_pinned
    with_caches(pins: 2) do |(a, b), (_, tb), store|
      opening = (1..3000).to_a
      assert_equal 0, warm(a, opening + [1]*50, 'A')
      # B parts from A (resident in the other slot) at 3000: prefill stops there and pins it.
      assert_equal 0, warm(a, opening + [2]*50, 'B')
      assert_equal [3000], store.pins.map { |pin| pin.tokens.size }
      assert_equal 1, store.stats.to_h[:opening_pins]
      assert_equal 3000, warm(b, opening + [3]*50, 'C')
      assert_equal opening + [3]*49, tb.tokens
      assert_equal 'pin', b.outcome.path
    end
    # Without pins nothing is planned.
    with_caches do |(a, _), _, store|
      opening = (1..3000).to_a
      warm(a, opening + [1]*50, 'A')
      warm(a, opening + [2]*50, 'B')
      assert_empty store.pins
    end
  end

  def test_a_short_opening_two_keys_started_with_is_pinned_once_seen_twice
    with_caches(slots: 1, pins: 2) do |(a, b), (_, tb), store|
      opening = (1..4100).to_a
      assert_equal 0, warm(a, opening + [1]*20_000, 'A')
      warm(a, [7]*20, 'other') # Parks A ...
      store.entries.clear # ... and loses it: nothing resident or parked opens the same way.
      assert_empty store.pins
      assert_equal 0, warm(a, opening + [2]*20_000, 'B')
      # Seen with two continuations: the longest such opening is pinned.
      assert_equal [4096], store.pins.map { |pin| pin.tokens.size }
      assert_equal 4096, warm(b, opening + [3]*20_000, 'C')
      assert_equal 'pin', b.outcome.path
      assert_equal opening + [3]*19_999, tb.tokens
    end
  end

  def test_short_pins_are_counted_apart_and_kept_three_times_as_many
    store = Citron::SessionStore.new
    pin = Struct.new(:tokens, :bytes, :origin)
    long = Array.new(3) { |i| pin.new([i]*8192, 1) }
    short = Array.new(5) { |i| pin.new([i]*2048, 1) }
    store.pins.concat(long + short)
    store.send(:drop_pins, 1)
    # The most recently used (last) of each kind stay: 1 long, 3 short.
    assert_equal [long.last, *short.last(3)], store.pins
  ensure
    store&.close
  end

  def test_openings_of_two_layouts_are_sighted_pinned_and_restored_apart
    store = Citron::SessionStore.new
    opening = (1..2048).to_a
    pin = ->(layout) { Citron::PromptCache::Parked.new(nil, opening, [], [], nil, {}, 1, false, layout) }
    refute store.sighted(opening, 1, 2, [:plain])
    refute store.sighted(opening, 2, 2, [:looped])
    assert store.sighted(opening, 3, 2, [:plain])
    assert store.pin(pin.([:plain]), 2, nil)
    # The other layout's sighting still counts, and it gets a pin of its own.
    assert store.sighted(opening, 4, 2, [:looped])
    assert store.pin(pin.([:looped]), 2, nil)
    refute store.sighted(opening, 5, 2, [:plain])
    refute store.sighted(opening, 5, 2, [:looped])
    [[:plain], [:looped]].each { |layout| assert_equal layout, store.pin_for(opening + [9], 0, 2048, layout).layout }
    # A pin from disk replaces the one of its own layout only.
    saved = pin.([:looped])
    store.disk = Struct.new(:pins) { def take_pins(_) = pins }.new([saved])
    store.restore_pins([:looped], 2)
    assert_equal [[:looped], [:plain]], store.pins.map(&:layout).sort
    assert_same saved, store.pin_for(opening + [9], 0, 2048, [:looped])
  ensure
    store&.disk = nil
    store&.close
  end

  # Two requests take turns on one cache at their prefill pauses, as
  # SlotScheduler runs them: each pin holds its own prompt's rows.
  def test_pins_hold_their_own_rows_when_requests_interleave
    with_caches(pins: 8) do |(_, b), _, store|
      shared = (1..17_000).to_a
      other = (100_001..117_050).to_a
      warm(b, shared + [1]*50, 'C') # Sights the opening once.
      pause = ->(_ = nil) { Fiber.yield }
      fibers = [[other, 'A'], [shared + [2]*50, 'B']].map do |ids, key|
        Fiber.new { b.generate(ids, 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: key, pause: pause); :done }
      end
      until fibers.empty?
        fiber = fibers.shift
        fibers << fiber unless fiber.resume == :done
      end
      refute_empty store.pins
      store.pins.each { |pin| assert_equal pin.tokens, pin.kv, "pin of #{pin.tokens.size}" }
    end
  end

  # An error from the caller's block leaves the device state whole.
  def test_a_failing_caller_block_keeps_the_resident_conversations
    with_caches do |(a, _), (ta, _), _|
      warm(a, (1..300).to_a, 'K')
      ta.define_singleton_method(:step) { |_| [[0], [0.0]] }
      sampling = Object.new
      def sampling.for_generation(*) = self
      def sampling.sample(*) = 5
      def sampling.after_token(*) = self
      assert_raises(TypeError) do
        Citron::Vocab.stub(:eog?, false) do
          a.generate([9]*50, 4, sampling: sampling, seed: 1, reuse: true, key: 'other') { raise TypeError, 'bad reply' }
        end
      end
      assert_includes a.residents.map(&:key), 'K'
      assert_equal 299, a.residents.find { |r| r.key == 'K' }.size
    end
  end

  def test_agents_sharing_a_key_and_an_opening_are_separate_branches
    main = (1..30_000).to_a
    subagent = main.first(20_000) + [-1]*10_000
    refute Citron::SessionStore.same_branch?(main, subagent)
    refute Citron::SessionStore.same_branch?(subagent, main)
    assert Citron::SessionStore.same_branch?(main, main + [1]*500)
    assert Citron::SessionStore.same_branch?(main, main.first(28_000) + [-1]*4000)
  end

  def test_the_budget_counts_the_checkpoints_of_idle_slots
    store = Citron::SessionStore.new(ram_mib: 4)
    with_caches(store: store) do |(a, _), targets, _|
      targets.each { |t| def t.state_bytes = 200_000 }
      ['A', 'B', 'C', 'D'].each_with_index do |key, i|
        warm(a, ((i*100_000)...(i*100_000+30_000)).to_a, key)
        assert_operator store.held_bytes, :<=, store.budget, "after #{key}"
      end
    end
  end

  def test_trimming_to_the_limit_is_not_blamed_on_host_memory
    store = Citron::SessionStore.new(ram_mib: 1)
    store.add(Citron::PromptCache::Parked.new('k', [1], [], nil, nil, {}, 2*1024**2, false, nil))
    _, err = capture_io { store.relieve }
    assert_match(/over its limit/, err)
  ensure
    store.close
  end
end
