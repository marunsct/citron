require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/replica'
require_relative '../lib/citron/slot_scheduler'

# Two prompt caches (two GPUs' replicas) that share one session store: a
# conversation parked by one resumes on the other without prefilling.
class SharedStoreTest < Minitest::Test
  # Device regions hold [tokens, attention rows]; region 0 is live.
  class Target
    attr_reader :swaps, :seen
    attr_accessor :sampling
    def initialize(slots)
      @seen = []
      @regions = Array.new(slots) { [[],[]] }
      @swaps = []
    end
    def tokens = @regions[0][0]
    def position = tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(into: nil) = position
    def slot_tokens(region) = @regions[region][0]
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
        data.concat(@regions[0][1].first(n))
      end
    end
  end

  def with_caches(slots: 2, store: Citron::SessionStore.new)
    targets = [Target.new(slots), Target.new(slots)]
    queue = targets.dup
    caches = Array.new(2) { Citron::PromptCache.new(nil,nil,32768,slots:slots,sessions:8,store:store) }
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
      assert_empty ta.tokens
      assert_nil a.residents.find { |r| r.key == 'K' }
      assert_equal convo.size-1, warm(b, convo+[7], 'K')
      assert_equal 'K', b.residents.find { |r| r.size == 300 }.key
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

  def test_store_grows_past_its_size_only_while_the_host_has_memory
    Tempfile.create('meminfo') do |info|
      plenty = "MemTotal: 64000000 kB\nMemAvailable: 30000000 kB\n"
      info.write(plenty)
      info.flush
      store = Citron::SessionStore.new(ram_mib: 1, max_mib: 3, meminfo: info.path)
      assert_equal 3*1024**2, store.budget
      entry = ->(key) { Citron::PromptCache::Parked.new(key, [1], [], nil, nil, {}, 1024**2, false, nil) }
      %w[a b c].each { |k| store.add(entry.(k)) }
      store.trim(10, 0, nil)
      assert_equal %w[a b c], store.entries.map(&:key)
      File.write(info.path, "MemTotal: 64000000 kB\nMemAvailable: 1000000 kB\n")
      store.instance_variable_set(:@read_at, nil)
      assert_equal 1024**2, store.budget
      store.trim(10, 0, nil)
      assert_equal %w[c], store.entries.map(&:key) # Oldest first.
      store.close
    end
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
end
