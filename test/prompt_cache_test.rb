require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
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
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      if stored_tokens
        @rows = data.first(n)
      else
        data.concat(@rows.first(n))
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def test_wide_prefill_uses_expert_geometry_not_display_name
    meta = {'general.file_type'=>23, 'general.name'=>'Bf16', 'qwen4exp.embedding_length'=>2048,
            'qwen4exp.expert_feed_forward_length'=>512, 'qwen4exp.expert_count'=>256, 'qwen4exp.expert_used_count'=>8}
    tensor = Struct.new(:type)
    model = Struct.new(:metadata,:tensors).new(meta, {'blk.0.ffn_gate_exps.weight'=>tensor.new('IQ2_XXS'),
                                                     'blk.0.ffn_down_exps.weight'=>tensor.new('IQ3_S')})
    assert_equal 768, Citron::Qwen4.prefill_batch(32767,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(32768,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(262144,model:model,verifier:true)
    assert_equal 128, Citron::Qwen4.prefill_batch(65536,model:model,looped:true)
    meta['qwen4exp.expert_count'] = 128
    assert_equal 512, Citron::Qwen4.prefill_batch(65536,model:model,verifier:true)
  end

  def test_vulkan_kv_chunks
    skip unless ENV['CITRON_VULKAN_MODEL'] && defined?(Citron::Compute::Context)
    vk = Citron::Compute
    io = Citron::SpillFile.open
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      # A final partial chunk and a nonzero file offset exercise both cursors.
      bytes = (1..37).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.transfer_kv(ctx,0,0,64,bytes.size,io.fileno,11,false)
      assert_equal bytes,io.pread(bytes.size,11)
      vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true)
      assert_equal bytes,vk.transfer_kv(ctx,512,0,64,bytes.size,nil,nil,false)
      io.truncate(11+bytes.size-1)
      assert_raises(IOError) { vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true) }
    end
  ensure
    io&.close
  end

  def test_vulkan_zero_regions
    skip unless ENV['CITRON_VULKAN_MODEL'] && defined?(Citron::Compute::Context)
    vk = Citron::Compute
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      bytes = (1..64).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.zero_regions(ctx,vk.pack_ranges([[4,8],[40,4]]),2)
      expected = (1..64).to_a
      expected[4,8] = [0]*8
      expected[40,4] = [0]*4
      assert_equal expected.pack('L*'),vk.transfer_kv(ctx,0,0,64,bytes.size,nil,nil,false)
      assert_raises(RuntimeError) { vk.zero_regions(ctx,[2,4].pack('Q*'),1) }
    end
  end

  def test_vulkan_session_restore
    path = ENV['CITRON_VULKAN_MODEL']
    skip unless path && defined?(Citron::Compute::Context)
    [:file,:ram].each do |storage|
      c = Citron::PromptCache.new(Citron::GGUF.new(path),nil,4096,sessions:2,storage:storage)
      # Exercise a full prompt batch and a tail before switching sessions.
      a = Array.new(69) { |i| 100+i }
      assert_equal 0,warm(c,a,'a')
      target = c.instance_variable_get(:@target)
      expected = [a.last,3].map { |id| target.step(id) }
      assert_equal 0,warm(c,a.reverse,'b')
      kv = c.instance_variable_get(:@parked).first.kv
      if storage == :file
        assert_kind_of File,kv
        assert_equal target.kv_bytes(a.size+1),kv.size
        refute File.exist?(kv.path)
      else
        assert_kind_of Array,kv
        assert_nil c.instance_variable_get(:@spill)
      end
      # First restore a shorter prefix, then the live end of the sequence.
      assert_equal a.size-1,warm(c,a,'a')
      assert_equal expected.first,target.step(a.last)
      assert_equal a.size-1,warm(c,a.reverse,'b')
      assert_equal a.size,warm(c,a+[3],'a')
      assert_equal expected.last,target.step(3)
    ensure
      c&.close
    end
  end

  def test_cached_wide_tails_cover_aligned_remainders_and_short_tails_do_not_depend_on_the_first_prompt
    graph = Citron::Qwen4PromptGraph
    [16,511,1024,4095].each do |first|
      modes = graph.tail_modes(4096,first,cached:true)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      assert_equal [[32,14],[16,21],[8,38],[4,39]], modes.select { |w,_| w < 128 }
      (0...4096).step(128) do |n|
        assert_equal 0, widths.take_while { |w| w >= 128 }.reduce(n) { |left,w| left % w }
      end
      assert_empty [2048,1024,512,256,128] - widths
    end
    refute_includes graph.tail_modes(4096,511).map(&:first), 2048
    # One-shot generation keeps the remainder of its known prompt.
    assert_equal [[384,20],[32,14],[31,21]], graph.tail_modes(512,511)
    assert_equal [[384,20],[32,14],[16,21],[8,38],[4,39]], graph.tail_modes(512,511,cached:true)
    # Every mode fits the native extra command slots (2..39).
    assert graph.tail_modes(4096,4095,cached:true).all? { |_,mode| mode.between?(2,39) }
  end

  def with_cache(sessions: 4, ram_mib: 8192, target: Target, share: true)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib,share:share)
    open = ->(*, **, &ready) { ready.call(target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_wide_cached_graph_keeps_large_tails_after_a_short_first_request
    [31,511,1025,3969].each do |tokens|
      modes = Citron::Qwen4PromptGraph.tail_modes(4096,tokens)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_includes widths, 3968
      assert_includes widths, 1024
      assert_includes widths, 256
      assert_equal slots.uniq, slots
      assert_empty slots & [Citron::Compute::SAVE_STATE,Citron::Compute::LOAD_STATE]
    end
  end

  # Checkpoints thin out with distance from the tail. The kept set stays valid
  # as the tail advances, so a dropped position is never needed again, and a
  # rewind of d tokens re-prefills at most max(SPACING, GROWTH*d) tokens.
  def test_checkpoints_thin_out_geometrically_from_the_tail
    spacing = Citron::PromptCache::SPACING
    growth = Citron::PromptCache::GROWTH
    thin = Citron::PromptCache.method(:thin_checkpoints)
    {32 => 12, 128 => 16}.each do |blocks,limit|
      set = []
      tails = (1..blocks).flat_map { |i| [i*spacing-1234, i*spacing] }
      tails.each do |tail|
        kept = thin.(set,tail)
        assert_empty kept - set
        set = kept << tail
      end
      tail = tails.last
      assert_operator set.size, :<=, limit
      (spacing...tail).step(997) do |r|
        nearest = ([0] + set.select { |n| n <= r }).max
        assert_operator r-nearest, :<=, [spacing, growth*(tail-r)].max
      end
    end
  end

  # With room for them every checkpoint stays; when the budget is short they
  # thin out before the oldest are dropped, and those near the tail stay.
  def test_checkpoints_thin_out_only_when_the_budget_is_short
    fine = Citron::PromptCache::FINE_WINDOW
    [true, false].each do |room|
      with_cache do |c|
        warm(c, [1]*9, 'a')
        c.stub(:state_bytes, 1000) do
          c.stub(:budget, room ? 10**9 : 12_000) do
            points = (1..16).to_h { |i| [i*8192, 'x'] }
            c.send(:checkpoints=, points)
            c.stub(:snapshot, 'x') { c.send(:checkpoint, 17*8192) }
          end
        end
        kept = c.instance_variable_get(:@checkpoints).keys
        assert_includes kept, 17*8192
        assert_empty points_near(17*8192, fine) - kept
        room ? assert_equal(17, kept.size) : assert_operator(kept.min, :<, 40_000)
        assert_operator kept.size, :<=, 12 unless room
      end
    end
  end

  def points_near(tail, window) = (1..17).map { |i| i*8192 }.select { |n| n >= tail-window }

  def test_generation_skips_a_checkpoint_close_to_the_previous_one
    with_cache do |c|
      target = c.instance_variable_get(:@target) || (c.prepare(@sampling,[1]); c.instance_variable_get(:@target))
      def target.step(id) = (@tokens << id; [7,1.0].pack('L<e'))
      Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
        short = Array.new(Citron::PromptCache::MIN_TAIL) { |i| 100+i }
        c.generate(short,2,sampling:@sampling,seed:1,reuse:true,key:'a') { }
        assert_empty c.instance_variable_get(:@checkpoints)
        long = Array.new(Citron::PromptCache::MIN_TAIL+1) { |i| 200+i }
        c.generate(long,2,sampling:@sampling,seed:1,reuse:true,key:'b') { }
        assert_equal [long.size-1], c.instance_variable_get(:@checkpoints).keys
        # A prompt-only request still saves its end.
        assert_equal short.size-1, (warm(c,short,'c'); c.instance_variable_get(:@checkpoints).keys.max)
      end
    end
  end

  # Recurrent state as host strings, filled in place when the cache hands
  # back the strings of a session it no longer keeps (as Qwen4Verifier does).
  class StateTarget < Target
    attr_reader :reused
    def initialize
      super
      @reused = 0
    end
    def state = [position,@tokens.sum].pack('Q2')
    def snapshot(into: nil)
      return [[state],position] unless into
      @reused += 1
      into.first[0,16] = state
      [[into.first],position]
    end
    def rewind(n,saved)
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
      raise 'wrong state' unless n.zero? ? saved.nil? : saved.first == [state]
    end
    def step(id)
      @rows[position] = id
      @tokens << id
      [7,1.0].pack('L<e')
    end
  end

  def test_parked_state_strings_are_reused_without_corrupting_kept_sessions
    with_cache(sessions:2, target: StateTarget) do |c|
      Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
        prompts = %w[A B C D].to_h { |k| [k,[1,k.ord,3]] }
        prompts.each { |k,ids| c.generate(ids,2,sampling:@sampling,seed:1,reuse:true,key:k) { } }
        target = c.instance_variable_get(:@target)
        assert_operator target.reused, :>=, 1
        assert_equal ['C'], c.instance_variable_get(:@parked).map(&:key)
        # C's state sits in strings recycled from A or B; resuming checks it.
        assert_equal 4, warm(c,[1,'C'.ord,3,7,9],'C')
        assert_equal 4, warm(c,[1,'D'.ord,3,7,9],'D')
      end
    end
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      # The last checkpoint before 12000: every 2048 tokens near the end of the prompt.
      assert_equal 10240,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    # Without copying openings across keys, which would serve A from C.
    with_cache(ram_mib:1, share:false) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  # Per-request sampling settings reach the resident graph without recording
  # it again, so switching them keeps the live session and its KV.
  def test_sampling_changes_reuse_the_recorded_graph
    builds = []
    cache = Citron::PromptCache.new(nil,nil,32768)
    target = Target.new
    open = lambda do |*, **options, &ready|
      builds << options.slice(:candidates,:penalties)
      ready.call(target)
    end
    Citron::Qwen4Verifier.stub(:open, open) do
      settings = [Citron::Sampling.new, Citron::Sampling.new(temperature:0), Citron::Sampling.new(top_k:3),
                  Citron::Sampling.new(presence_penalty:1.5,repetition_penalty:1.1), Citron::Sampling.new(top_k:64)]
      settings.each_with_index do |sampling,i|
        cache.generate([1,2,3,4+i],0,sampling:sampling,seed:1,reuse:true)
        assert_same sampling,target.sampling
        assert_equal 3,cache.cached_tokens if i.positive?
      end
    end
    assert_equal [{candidates:64,penalties:true}],builds
  ensure
    cache.close
  end
  def test_a_new_key_copies_another_keys_parked_opening
    with_cache(sessions: 4) do |cache|
      opening = (1..5000).to_a
      assert_equal 0, warm(cache, opening + [1]*50, 'A')
      assert_equal 0, warm(cache, [9]*50, 'X') # Parks A.
      # The last checkpoint within the 5000 shared tokens is at 4096.
      assert_equal 4096, warm(cache, opening + [2]*50, 'B')
      assert_equal 'shared', cache.outcome.path
      assert_equal 1, cache.stats.to_h[:shared_restores]
      # A stays parked and resumes whole.
      assert_equal 5049, warm(cache, opening + [1]*50 + [3], 'A')
      assert_equal 0, warm(cache, opening.first(900) + [4]*50, 'C')
    end
    with_cache(share: false) do |cache|
      opening = (1..5000).to_a
      warm(cache, opening + [1]*50, 'A')
      warm(cache, [9]*50, 'X')
      assert_equal 0, warm(cache, opening + [2]*50, 'B')
    end
  end
end
