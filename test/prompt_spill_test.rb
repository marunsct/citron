require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptSpillTest < Minitest::Test
  # Target snapshots: [state ranges, embedding history].
  class Target
    attr_accessor :position
    def state_bytes = 32
    def snapshot(into: nil) = [[format('%032d',position)], "history #{position}"]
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

  def cache(target = SessionTarget.new, sessions:4, ram_mib:8192)
    c = Citron::PromptCache.new(nil,nil,1 << 20,sessions:sessions,ram_mib:ram_mib,storage: :file)
    c.instance_variable_set(:@target,target)
    c.define_singleton_method(:bind) { |*| } # Keep the stub target instead of building graphs.
    c
  end

  def warm(c,key,ids)
    c.generate(ids,0,sampling:Citron::Sampling.new,seed:1,reuse:true,key:key)
    c.cached_tokens
  end

  def test_live_session_rewinds_and_extends_without_spilling_kv
    target = SessionTarget.new
    def target.transfer_kv(*) = raise('unexpected KV transfer')
    c = cache(target)
    assert_equal 0,warm(c,'a',[1,2,3])
    target.prefill([3,4,5]) {} # Simulate decoding past the prompt checkpoint.
    assert_equal 2,warm(c,'a',[1,2,3,4,6,7])
    assert_equal 5,warm(c,'a',[1,2,3,4,6,7,8])
  ensure
    c&.close
  end

  def test_session_eviction_and_close
    c = cache(sessions:3)
    %w[a b c].each { |k| assert_equal 0,warm(c,k,[1,k.ord,3]) }
    parked = c.instance_variable_get(:@parked)
    a,b = parked.map(&:kv)
    assert_equal 2,warm(c,'a',[1,97,4])
    assert a.closed?
    refute b.closed?
    assert_equal 0,warm(c,'d',[5,6,7])
    assert b.closed?
    assert_equal 0,warm(c,'b',[1,98,3])
    files = parked.map(&:kv)
    c.close
    assert files.all?(&:closed?)
  end

  def test_shared_checkpoint_survives_unkeyed_branch
    c = cache(sessions:2)
    a = Array.new(20000,1)
    b = Array.new(20000,2)
    b[0,9000] = a.first(9000)
    assert_equal 0,warm(c,nil,a)
    assert_equal 8192,warm(c,nil,b)
    assert_equal 19999,warm(c,nil,a)
    assert_equal 19999,warm(c,nil,b)
    assert_equal 8192,warm(c,nil,a.first(10000))
  ensure
    c&.close
  end

  def test_parked_kv_counts_toward_budget
    c = cache(ram_mib:1)
    ids = Array.new(40000,1)
    %w[a b c].each { |k| assert_equal 0,warm(c,k,ids) }
    assert_equal ['b'],c.instance_variable_get(:@parked).map(&:key)
    assert_equal 39999,warm(c,'b',ids)
    assert_equal 0,warm(c,'a',ids)
  ensure
    c&.close
  end

  def test_file_is_unlinked_and_slots_are_reused
    spill = Citron::SpillFile.new(8)
    assert_empty Dir.glob(File.join(Dir.tmpdir, "citron-#{Process.pid}-*"))
    a = spill.store(['abc','defgh'])
    b = spill.store(['12345678'])
    assert_equal ['abc','defgh'], spill.load(a,[3,5])
    assert_equal ['12345678'], spill.load(b,[8])
    spill.release(a)
    assert_equal a, spill.store(['zzzzzzzz'])
    assert_equal ['zzzzzzzz'], spill.load(a,[8])
  ensure
    spill&.close
  end

  def test_vulkan_target_and_draft_share_one_checkpoint_slot
    target = Struct.new(:state_bytes,:snapshot).new(8,[['abcd','efgh'],[9,8,7]])
    draft = Struct.new(:state_bytes,:snapshot).new(6,[7,19,['ij','klmn']])
    c = Citron::PromptCache.new(nil,nil,4096,storage: :file)
    c.instance_variable_set(:@target,target)
    c.instance_variable_set(:@drafter,draft)
    c.send(:checkpoint,19)
    entry = c.instance_variable_get(:@checkpoints).fetch(19)
    assert_equal 'abcdefghijklmn',c.instance_variable_get(:@spill).instance_variable_get(:@io).pread(14,0)
    assert_equal [target.snapshot,draft.snapshot],c.send(:saved_state,entry)
  ensure
    c&.close
  end

  def test_checkpoints_round_trip_through_the_file
    target = Target.new
    c = cache(target)
    [8192, 16384, 20000].each do |pos|
      target.position = pos
      c.send(:checkpoint, pos)
    end
    table = c.instance_variable_get(:@checkpoints)
    # Only the newest position survives among non-multiples of the spacing.
    assert_equal [8192, 16384, 20000], table.keys
    table.each do |pos, entry|
      state, draft = c.send(:saved_state, entry)
      assert_equal [[format('%032d', pos)], "history #{pos}"], state
      assert_nil draft
    end
    # A newer non-multiple replaces 20000 and reuses its slot.
    slot = table[20000].first.first
    target.position = 24000
    c.send(:checkpoint, 24000)
    table = c.instance_variable_get(:@checkpoints)
    assert_equal [8192, 16384, 24000], table.keys
    assert_equal slot, table[24000].first.first
    assert_equal [format('%032d', 24000)], c.send(:saved_state, table[24000]).first.first
    # Rewinding to the start finds no checkpoint and resets the target.
    assert_equal [nil, nil], c.send(:saved_state, table[0])
  ensure
    c&.close
  end
end
