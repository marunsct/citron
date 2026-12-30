require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/slot_scheduler'

class SlotsTest < Minitest::Test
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

  def with_cache(slots)
    cache = Citron::PromptCache.new(nil,nil,32768,slots:slots)
    target = Target.new(slots)
    open = ->(*, slots:, **, &ready) { ready.call(target) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache, target }
  ensure
    cache.close
  end

  def warm(cache, ids, key = nil, pause: nil, sampling: Citron::Sampling.new)
    cache.generate(ids,0,sampling:sampling,seed:1,reuse:true,key:key,pause:pause)
    cache.cached_tokens
  end

  def test_resident_slots_keep_conversations_without_parking_to_host
    with_cache(2) do |cache, target|
      assert_equal 0, warm(cache,[1,2,3],'A')
      assert_equal 0, warm(cache,[4,5,6],'B')
      assert_empty cache.instance_variable_get(:@parked)
      assert_equal 2, warm(cache,[1,2,3,7],'A')
      assert_equal 2, warm(cache,[4,5,6,8],'B')
      assert_empty cache.instance_variable_get(:@parked)
      assert_equal [1,1,1], target.swaps
      # A third conversation takes the least recently used slot (A's), which parks A in host RAM.
      assert_equal 0, warm(cache,[9,9,9],'C')
      assert_equal ['A'], cache.instance_variable_get(:@parked).map(&:key)
      assert_equal 3, warm(cache,[4,5,6,8,1],'B')
    end
  end

  # A stage and a subagent it runs send the same key with different
  # prompts: each keeps its own slot, and neither overwrites the other.
  def test_agents_sharing_a_key_keep_a_slot_each
    with_cache(3) do |cache, _|
      main = (1..40).to_a
      sub = [1,2,3] + (500..540).to_a
      assert_equal 0, warm(cache,main,'S')
      assert_equal 0, warm(cache,sub,'S')
      assert_equal main.size-1, warm(cache,main+[0],'S')
      assert_equal sub.size-1, warm(cache,sub+[0],'S')
      assert_empty cache.instance_variable_get(:@parked)
      assert_equal 1, cache.store.stats.to_h[:branches]
      assert_equal %w[S S], cache.residents.map(&:key).compact
    end
  end

  # Without an empty slot, the other branch is parked, not overwritten.
  def test_a_branch_of_a_key_parks_the_other_when_no_slot_is_empty
    with_cache(1) do |cache, _|
      main = (1..40).to_a
      sub = [1,2,3] + (500..540).to_a
      warm(cache,main,'S')
      assert_equal 0, warm(cache,sub,'S')
      assert_equal [main.size-1], cache.instance_variable_get(:@parked).map { |e| e.tokens.size }
      assert_equal main.size-1, warm(cache,main+[0],'S')
      # Resuming main parked the subagent's branch in turn.
      assert_equal sub.size-1, warm(cache,sub+[0],'S')
      assert_equal main.size, warm(cache,main+[0,7],'S')
    end
  end

  def test_unkeyed_requests_find_their_prefix_in_any_slot
    with_cache(3) do |cache, _|
      a = (1..40).to_a
      b = (100..140).to_a
      assert_equal 0, warm(cache,a)
      assert_equal 0, warm(cache,b)
      assert_equal a.size-1, warm(cache,a+[0])
      assert_equal b.size-1, warm(cache,b+[0])
      assert_empty cache.instance_variable_get(:@parked)
    end
  end

  def test_prefill_chunks_interleave_and_each_slot_keeps_its_rows
    with_cache(2) do |cache, target|
      a = Array.new(20_000) { |i| i }
      b = Array.new(20_000) { |i| -i-1 }
      samplings = {'A' => Citron::Sampling.new(presence_penalty: 1.5), 'B' => Citron::Sampling.new}
      fibers = [[a,'A'],[b,'B']].map do |ids,key|
        Fiber.new { warm(cache,ids,key,pause:-> { Fiber.yield },sampling:samplings[key]) }
      end
      turns = []
      until fibers.none?(&:alive?)
        fibers.each_with_index do |f,i|
          next unless f.alive?
          f.resume
          turns << i
        end
      end
      # Each 8K chunk is a turn: both prompts make progress before either finishes.
      assert_equal [0,1,0,1,0,1], turns.first(6)
      # Each chunk ran with its own request's penalty settings.
      target.seen.each { |first,sampling| assert_same samplings[first.negative? ? 'B' : 'A'], sampling }
      assert_equal 19_999, warm(cache,a+[1],'A')
      assert_equal 19_999, warm(cache,b+[1],'B')
      assert_empty cache.instance_variable_get(:@parked)
      refute_empty target.swaps
    end
  end

  def test_graph_buffers_are_slot_major_and_swaps_move_only_occupied_rows
    g = Citron::Graph.allocate
    {words: 100, slots: 3, slot_buffers: [], kv_layout: [], zero: [], capacity: 10, swap_scratch: 5000}.each do |k,v|
      g.instance_variable_set(:"@#{k}", v)
    end
    kv = g.send(:kv_buffer, 10, 4)          # 10 rows of 4 words
    st = g.send(:state, 5)
    pooled = g.send(:kv_buffer, 3, 2, 4)    # one row per four tokens
    assert_equal [100, 220, 235], [kv, st, pooled]
    assert_equal 253, g.instance_variable_get(:@words)
    assert_equal [40, 5, 6], [kv, st, pooled].map { |o| g.slot_stride(o) }
    assert_equal [[st,5]], g.zero
    assert_equal [[kv,4,1],[pooled,2,4]], g.instance_variable_get(:@kv_layout)
    calls = []
    Citron::Compute.stub(:swap_regions, ->(*args) { calls << args }) do
      g.swap_slot(:ctx, 2, 7)
      g.swap_slot(:ctx, 0, 7)
    end
    assert_equal 1, calls.size
    _, triples, count, scratch, bytes = calls.first
    assert_equal [[kv*4,(kv+80)*4,28*4],[st*4,(st+10)*4,5*4],[pooled*4,(pooled+12)*4,2*4]], triples.unpack('Q*').each_slice(3).to_a
    assert_equal [3, 20000, Citron::Graph::SWAP_SCRATCH_WORDS*4], [count, scratch, bytes]
  end

  def test_scheduler_interleaves_requests_and_queues_beyond_the_slots
    scheduler = Citron::SlotScheduler.new(2)
    log = Queue.new
    work = lambda do |name|
      lambda do |pause, out|
        3.times do |i|
          log << [name,i]
          out.call(name,i)
          sleep 0.03 # GPU work
          pause.call
        end
        name
      end
    end
    threads = %w[a b c].map do |name|
      Thread.new { [scheduler.run(:same, work.call(name)) { |*_| }, name] }.tap { sleep 0.01 }
    end
    assert_equal %w[a b c], threads.map { |t| t.value.first }
    order = Array.new(log.size) { log.pop }
    # c waits for a free slot, so it starts only after a or b finishes.
    first_c = order.index(['c',0])
    assert order.first(first_c).count { |n,_| n == 'a' } == 3 || order.first(first_c).count { |n,_| n == 'b' } == 3
    assert_operator order.index(['b',0]), :<, order.index(['a',2])
  ensure
    scheduler&.close
  end

  def test_scheduler_waits_for_a_compatible_configuration
    scheduler = Citron::SlotScheduler.new(4)
    log = Queue.new
    gate = Queue.new
    first = Thread.new do
      scheduler.run(:greedy, lambda { |pause,_| log << :greedy_start; gate.pop; pause.call; log << :greedy_end }) { }
    end
    sleep 0.05
    second = Thread.new { scheduler.run(:sampled, lambda { |_,_| log << :sampled }) { } }
    sleep 0.05
    gate << true
    [first,second].each(&:join)
    assert_equal %i[greedy_start greedy_end sampled], Array.new(log.size) { log.pop }
  ensure
    scheduler&.close
  end

  # A target whose next token depends on the whole sequence in a region, so
  # that a step applied to the wrong region shows up in the output.
  class BatchTarget < Target
    attr_reader :batches
    def initialize(slots)
      super
      @batches = []
    end
    def self.next_token(tokens) = tokens.each_with_index.sum { |t,i| t*(i+1) } % 97 + 1
    def row(tokens) = [BatchTarget.next_token(tokens), 1.0, 0, 0.0].pack('L<eL<e')
    def batch_widths = (2..8).to_a
    def step(id)
      tokens << id
      row(tokens)
    end
    def step_batch(rows)
      raise 'distinct regions' unless rows.map(&:first).uniq.size == rows.size
      @batches << rows.map { |r,_,s| [r,s] }
      rows.map do |region,id,_|
        @regions[region][0] << id
        row(@regions[region][0])
      end
    end
  end

  def test_decoding_requests_share_batched_steps_and_keep_their_own_sequences
    slots = 3
    cache = Citron::PromptCache.new(nil,nil,32768,slots:slots)
    target = BatchTarget.new(slots)
    open = ->(*, slots:, batched:, **, &ready) { assert batched; ready.call(target) }
    scheduler = Citron::SlotScheduler.new(slots, quantum: 4)
    prompts = Array.new(slots) { |i| Array.new(5+i) { |j| 10*i+j+1 } }
    samplings = Array.new(slots) { |i| Citron::Sampling.new(temperature: 0, presence_penalty: i) }
    limit = 12
    outputs = Citron::Qwen4Verifier.stub(:open, open) do
      Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
        prompts.each_with_index.map do |ids,i|
          Thread.new do
            out = []
            work = ->(pause, emit) { cache.generate(ids,limit,sampling:samplings[i],seed:1,reuse:true,key:"c#{i}",pause:pause) { |id| emit.call(id) } }
            scheduler.run(:shared, work, prepare: -> { cache.prepare(samplings[i],ids) }) { |id| out << id }
            out
          end
        end.map(&:value)
      end
    end
    prompts.each_with_index do |ids,i|
      sequence = ids.dup
      expected = Array.new(limit) { sequence << BatchTarget.next_token(sequence); sequence.last }
      assert_equal expected, outputs[i], "conversation #{i}"
    end
    refute_empty target.batches
    assert_includes target.batches.map(&:size), slots
    # Every row carries its own request's sampling, matched through the slot's region.
    target.batches.flatten(1).each { |_,s| assert_includes samplings, s }
    refute cache.pending?
  ensure
    scheduler&.close
    cache&.close
  end

  # Every request loses its state with a failed pass, but only those in it
  # may have caused it. The others run again elsewhere.
  def test_a_failed_pass_blames_only_its_own_rows
    [[[3], [1, 1, 1]], [[], [0, 1, 0]]].each do |widths, blamed|
      cache = Citron::PromptCache.new(nil, nil, 32_768, slots: 3)
      target = BatchTarget.new(3)
      target.define_singleton_method(:batch_widths) { widths }
      target.define_singleton_method(:step_batch) { |_| raise 'rotary positions out of step' }
      target.define_singleton_method(:step) { |id| id == 1 ? raise('rotary positions out of step') : super(id) }
      Citron::Qwen4Verifier.stub(:open, ->(*, **, &ready) { ready.call(target) }) do
        cache.prepare(nil, [0])
        rows = Array.new(3) { |i| Citron::PromptCache::Row.new(i, i, nil, cache.instance_variable_get(:@lifetime)) }
        cache.instance_variable_set(:@pending, rows.dup)
        cache.call
        assert_equal blamed, rows.map { |row| row.error.instance_of?(RuntimeError) ? 1 : 0 }
        assert_equal 3-blamed.sum, rows.count { |row| row.error.is_a?(Citron::PromptCache::Stale) }
      end
    ensure
      cache&.close
    end
  end

  # A drafter whose rings record, per device region, the next position it
  # expects features for (nil: any, after a reset).
  class Drafter
    attr_reader :batched_rows, :next
    def initialize(slots)
      @next = Array.new(slots)
      @pending = nil
      @batched_rows = []
    end
    def run(**) = yield(self)
    def taps = []
    def state_bytes = 0
    def snapshot
      flush_injection
      @next[0]
    end
    def rewind(state) = (@pending = nil; @next[0] = state.is_a?(Integer) ? state : nil)
    def inject(pos, n, source_row: 0, defer: false)
      raise 'unconsumed draft features' if @pending
      @pending = [pos,n]
      flush_injection unless defer
    end
    def flush_injection
      return unless @pending
      pos, n = @pending
      @pending = nil
      raise "region 0 expects #{@next[0]}, got #{pos}" unless @next[0].nil? || @next[0] == pos
      @next[0] = pos+n
    end
    def inject_rows(rows)
      raise 'unconsumed draft features' if @pending
      @batched_rows << rows.size
      rows.each do |region,pos|
        raise "region #{region} expects #{@next[region]}, got #{pos}" unless @next[region].nil? || @next[region] == pos
        @next[region] = pos+1
      end
    end
    def swap_slot(region)
      raise 'swapped with pending features' if @pending
      @next[0], @next[region] = @next[region], @next[0]
    end
  end

  class DraftTarget < BatchTarget
    def flush_deferred; end
    def slot_position(region) = @regions[region][0].size
    def region_sizes = @regions.map { |tokens,_| tokens.size }
    def draft_buffers = []
  end

  # Stands in for DFlash2.decode: one token per round, with its contract
  # for stop, emitted_anchor and the deferred injection.
  # guess: the anchor that must follow a sequence; nil if that is not known.
  def fake_speculation(calls, guess: BatchTarget.method(:next_token))
    lambda do |v,handle,_,anchor,limit,_,_,sampling,rng,_,_,_,stop: nil,emitted_anchor: false,&block|
      calls << emitted_anchor
      # Resuming, the live sequence must be this request's: its anchor
      # follows from it.
      raise 'speculating on another slot' if emitted_anchor && guess && guess.call(v.tokens) != anchor
      emitted = 0
      emit = ->(id) { block.call(id); (emitted += 1) < limit }
      live = emitted_anchor ? limit.positive? : emit.call(anchor)
      while live
        if stop&.call
          handle.flush_injection
          return [0,emitted,0,0,{},[anchor,sampling]]
        end
        sampling = sampling.after_token(anchor)
        handle.flush_injection
        pos = v.position
        row = v.step(anchor)
        handle.inject(pos,1,defer:true)
        anchor = sampling.sample(row,rng)
        live = emit.call(anchor)
      end
      [0,emitted,0,0,{},nil]
    end
  end

  # LangFix keeps a language phase per sequence, which batched rows carry.
  def test_langfix_requests_share_batched_steps
    slots = 2
    cache = Citron::PromptCache.new(nil,nil,32768,slots:slots,langfix:true)
    target = BatchTarget.new(slots)
    phases = []
    target.define_singleton_method(:langfix_phase=) { |phase| phases << phase }
    open = ->(*, slots:, batched:, langfix:, **, &ready) { assert batched; assert langfix; ready.call(target) }
    scheduler = Citron::SlotScheduler.new(slots, quantum: 4)
    prompts = Array.new(slots) { |i| Array.new(5+i) { |j| 10*i+j+1 } }
    sampling = Citron::Sampling.new(temperature: 0)
    limit = 8
    outputs = Citron::Qwen4Verifier.stub(:open, open) do
      Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
        Citron::LangFixPhase.stub(:new, ->(_,ids) { ids.dup }) do
          prompts.each_with_index.map do |ids,i|
            Thread.new do
              out = []
              work = ->(pause, emit) { cache.generate(ids,limit,sampling:sampling,seed:1,reuse:true,key:"c#{i}",pause:pause) { |id| emit.call(id) } }
              scheduler.run(:shared, work, prepare: -> { cache.prepare(sampling,ids) }) { |id| out << id }
              out
            end
          end.map(&:value)
        end
      end
    end
    prompts.each_with_index do |ids,i|
      sequence = ids.dup
      expected = Array.new(limit) { sequence << BatchTarget.next_token(sequence); sequence.last }
      assert_equal expected, outputs[i], "conversation #{i}"
    end
    assert_equal prompts.sort, phases.sort
    assert target.batches.any? { |rows| rows.size == 2 }, 'langfix requests never shared a step'
  ensure
    scheduler&.close
    cache&.close
  end

  def test_draft_requests_batch_while_others_decode_and_speculate_alone
    slots = 3
    cache = Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',slots:slots)
    target = DraftTarget.new(slots)
    drafter = Drafter.new(slots)
    open = ->(*, slots:, batched:, **, &ready) { assert batched; ready.call(target) }
    scheduler = Citron::SlotScheduler.new(slots, quantum: 4)
    prompts = Array.new(slots) { |i| Array.new(5+i) { |j| 10*i+j+1 } }
    sampling = Citron::Sampling.new(temperature: 0)
    limits = [10,14,40]
    calls = []
    outputs = Citron::Qwen4Verifier.stub(:open, open) do
      Citron::DraftGraph.stub(:new, ->(*, slots:, **) { assert_equal 3, slots; drafter }) do
        Citron::DFlash2.stub(:decode, fake_speculation(calls)) do
          Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
            prompts.each_with_index.map do |ids,i|
              Thread.new do
                out = []
                work = ->(pause, emit) { cache.generate(ids,limits[i],sampling:sampling,seed:1,reuse:true,key:"c#{i}",pause:pause,quantum:4) { |id| emit.call(id) } }
                scheduler.run(:shared, work, prepare: -> { cache.prepare(sampling,ids) }) { |id| out << id }
                out
              end
            end.map(&:value)
          end
        end
      end
    end
    prompts.each_with_index do |ids,i|
      sequence = ids.dup
      expected = Array.new(limits[i]) { sequence << BatchTarget.next_token(sequence); sequence.last }
      assert_equal expected, outputs[i], "conversation #{i}"
    end
    # Rows were batched, with every row's drafter fed, and the longest
    # conversation went back to speculating once it decoded alone.
    refute_empty target.batches
    assert_equal target.batches.map(&:size).sum, drafter.batched_rows.sum
    assert_includes calls, true
    # Every drafter ring holds features up to its sequence's position.
    assert_equal target.region_sizes, drafter.next
    refute cache.pending?
  ensure
    scheduler&.close
    cache&.close
  end

  # Verifies the drafted blocks of several regions in one call, as
  # Qwen4Verifier#verify_segments does, and keeps each accepted prefix.
  class SegmentTarget < DraftTarget
    attr_reader :segments
    def initialize(slots)
      super
      @segments = []
    end
    def segment_layouts = [[2,4],[3,2],[4,2]]
    def slot_penalty_history(_region) = nil
    def verify_segments(segments)
      raise 'pending segments' if @pending_segments
      raise 'distinct regions' unless segments.map(&:first).uniq.size == segments.size
      @segments << segments.map { |r,ids,_| [r,ids.size] }
      @pending_segments = segments
      segments.map do |region,ids,_|
        tokens = @regions[region][0]
        ids.each_index.map { |i| row(tokens + ids.first(i+1)) }
      end
    end
    def commit_segments(counts, defer: false)
      @pending_segments.zip(counts) { |(region,ids,_),n| @regions[region][0].concat(ids.first(n)) }
      @pending_segments = nil
    end
  end

  class SegmentDrafter < Drafter
    attr_reader :segment_rows, :forecasts
    # Each segment's "lattice" names what it was drafted from.
    def lattice_segments(segments, rows)
      flush_injection
      raise 'segments need distinct regions' unless segments.map(&:first).uniq.size == segments.size
      raise 'segments overflow the forecast' if segments.size*rows > 8
      (@forecasts ||= []) << [segments.size,rows]
      segments.map do |region,pos,anchor|
        raise "region #{region} drafts at #{pos} with features to #{@next[region]}" unless @next[region] == pos
        [region,pos,anchor]
      end
    end
    def inject_segments(segments)
      raise 'unconsumed draft features' if @pending
      raise 'too many feature rows' if segments.sum { |_,_,count,_| count } > 8
      segments.each do |region,pos,count,source_row|
        (@segment_rows ||= []) << source_row
        raise "region #{region} expects #{@next[region]}, got #{pos}" unless @next[region].nil? || @next[region] == pos
        @next[region] = pos+count
      end
    end
  end

  def test_draft_requests_speculate_together_with_batch_speculation
    slots = 3
    cache = Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',slots:slots,batch_speculate:true)
    target = SegmentTarget.new(slots)
    drafter = SegmentDrafter.new(slots)
    open = ->(*, slots:, batched:, **, &ready) { assert batched; ready.call(target) }
    scheduler = Citron::SlotScheduler.new(slots, quantum: 4)
    prompts = Array.new(slots) { |i| Array.new(5+i) { |j| 10*i+j+1 } }
    sampling = Citron::Sampling.new(temperature: 0)
    limits = [9,17,30]
    calls = []
    # The drafter guesses the sequence's next tokens, all but the last right,
    # from the forecast of its own region, whose features must be current.
    propose = lambda do |raw,anchor,width,_,_,_,_,history: nil|
      region,pos,drafted = raw
      raise 'lattice of another anchor' unless drafted == anchor && target.slot_position(region) == pos
      sequence = target.slot_tokens(region) + [anchor]
      guesses = Array.new(width-1) { sequence << BatchTarget.next_token(sequence); sequence.last }
      guesses[-1] += 1000
      guesses.map { |id| [id, {id=>1.0}] }
    end
    outputs = Citron::Qwen4Verifier.stub(:open, open) do
      Citron::DraftGraph.stub(:new, ->(*, slots:, **) { drafter }) do
        Citron::DFlash2.stub(:decode, fake_speculation(calls)) do
          Citron::DFlash2.stub(:propose_lattice, propose) do
            Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
              prompts.each_with_index.map do |ids,i|
                Thread.new do
                  out = []
                  work = ->(pause, emit) { cache.generate(ids,limits[i],sampling:sampling,seed:1,reuse:true,key:"c#{i}",pause:pause,quantum:4) { |id| emit.call(id) } }
                  scheduler.run(:shared, work, prepare: -> { cache.prepare(sampling,ids) }) { |id| out << id }
                  out
                end
              end.map(&:value)
            end
          end
        end
      end
    end
    prompts.each_with_index do |ids,i|
      sequence = ids.dup
      expected = Array.new(limits[i]) { sequence << BatchTarget.next_token(sequence); sequence.last }
      assert_equal expected, outputs[i], "conversation #{i}"
    end
    refute_empty target.segments, 'no request ever speculated in a batch'
    target.segments.each do |segments|
      assert_includes target.segment_layouts, [segments.size, segments.first.last]
    end
    assert_equal target.segments.map { |segments| [segments.size, segments.first.last] }, drafter.forecasts
    # Every drafter ring holds features up to its sequence's position.
    assert_equal target.region_sizes, drafter.next
    refute cache.pending?
  ensure
    scheduler&.close
    cache&.close
  end

  # Every row lists many candidates, the likeliest first.
  module ManyCandidates
    IDS = (1..60).to_a.freeze
    def self.row(tokens)
      best = BatchTarget.next_token(tokens)
      IDS.rotate(best).each_with_index.flat_map { |id,i| [id, 30.0-i/2.0] }.pack('L<e'*IDS.size)
    end
    def row(tokens) = ManyCandidates.row(tokens)
  end

  # A guided request next to a free one: each gets what it would alone,
  # whether they share plain steps or verification passes.
  def test_a_guided_request_shares_steps_and_rounds_with_a_free_one
    require_relative '../lib/citron/guided/request'
    pieces = Object.new
    def pieces.[](id) = '[],0123456789 xyz'[id % 17].b
    ending = 1000
    guide = lambda do
      list = Citron::Guided::Schema.compile({'type' => 'array', 'items' => {'type' => 'integer'}}, 'x')
      plan = Citron::Guided::Plan.new(pieces: pieces, ends: [ending], answer: Citron::Guided::Acceptor.of(list), report: Citron::Guided::Report.new)
      Citron::Guided::Guide.start(plan)
    end
    [0, 1].each do |temperature|
      [false, true].each do |speculate|
        cache = Citron::PromptCache.new(nil,nil,32768,draft:(speculate ? 'draft.gguf' : nil),slots:2,batch_speculate:speculate)
        target = (speculate ? SegmentTarget : BatchTarget).new(2).extend(ManyCandidates)
        drafter = SegmentDrafter.new(2)
        open = ->(*, **, &ready) { ready.call(target) }
        scheduler = Citron::SlotScheduler.new(2, quantum: 4)
        free = Citron::Sampling.new(temperature: temperature, top_k: 4, top_p: 1, presence_penalty: 0)
        samplings = [free, free.steer(guide: guide.call)]
        prompts = [[1,2,3,4], [5,6,7]]
        propose = lambda do |raw,anchor,width,sampling,rng,*,**|
          sequence = target.slot_tokens(raw[0]) + [anchor]
          Array.new(width-1) do
            q = sampling.target(ManyCandidates.row(sequence))
            sequence << (id = Citron::Sampling.draw(q,rng))
            sampling = sampling.after_token(id)
            [id,q]
          end
        end
        outputs = Citron::Vocab.stub(:tokens, [ending+1]) do
          Citron::Qwen4Verifier.stub(:open, open) do
            Citron::DraftGraph.stub(:new, ->(*, **) { drafter }) do
              Citron::DFlash2.stub(:decode, fake_speculation([], guess: nil)) do
                Citron::DFlash2.stub(:propose_lattice, propose) do
                  Citron::Vocab.stub(:eog?, ->(_,id) { id == ending }) do
                    prompts.each_with_index.map do |ids,i|
                      Thread.new do
                        out = []
                        work = ->(pause, emit) { cache.generate(ids,24,sampling:samplings[i],seed:1,reuse:true,key:"c#{i}",pause:pause,quantum:4) { |id| emit.call(id) } }
                        scheduler.run(:shared, work, prepare: -> { cache.prepare(samplings[i],ids) }) { |id| out << id }
                        out
                      end
                    end.map(&:value)
                  end
                end
              end
            end
          end
        end
        refute_empty(speculate ? target.segments : target.batches)
        text = outputs[1].map { |id| pieces[id] }.join
        assert samplings[1].instance_variable_get(:@guide).instance_variable_get(:@acceptor).advance(text), "#{text} is not the start of a list"
        assert_equal 24, outputs[0].size
        next if temperature == 1
        # Greedy: exactly the tokens each request takes alone.
        [free, free.steer(guide: guide.call)].each_with_index do |sampling,i|
          sequence = prompts[i].dup
          alone = []
          while alone.size < 24
            id = sampling.sample(ManyCandidates.row(sequence),Random.new(1))
            break if id == ending
            alone << id
            sequence << id
            sampling = sampling.after_token(id)
          end
          assert_equal alone, outputs[i], "speculate #{speculate}, request #{i}"
        end
      ensure
        scheduler&.close
        cache&.close
      end
    end
  end

  # Two or three draft requests batch until both ways have been measured,
  # then keep whichever is faster.
  def test_few_draft_requests_speculate_in_turns_while_that_measures_faster
    cache = Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',slots:4,draft_batch_adapt:true)
    window = ->(rate) { Struct.new(:rate).new(rate) }
    set = lambda do |rates,period|
      cache.instance_variable_set(:@decoding,Array.new(4) { |i| i < rates.size })
      cache.instance_variable_set(:@windows,rates.map { |r| window.call(r) })
      cache.instance_variable_set(:@period,period)
      cache.send(:crowded?)
    end
    refute set.call([300.0],{}), 'a lone request speculates'
    assert set.call([300.0,300.0],{}), 'batched steps are measured first'
    refute set.call([300.0,nil],{2=>0.008}), 'then each drafter'
    refute set.call([340.0,340.0],{2=>0.008}), '340 tok/s speculating beats 250 batched'
    assert set.call([190.0,190.0],{2=>0.008}), '190 does not'
    assert set.call([340.0,190.0],{2=>0.008}), 'the mean decides'
    assert set.call([900.0]*4,{4=>0.011}), 'four or more always batch'
    fixed = Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',slots:4)
    fixed.instance_variable_set(:@decoding,[true,true,false,false])
    fixed.instance_variable_set(:@windows,[window.call(900.0)]*2)
    fixed.instance_variable_set(:@period,{2=>0.008})
    assert fixed.send(:crowded?)
  ensure
    cache&.close
    fixed&.close
  end

  def test_adaptive_window_reports_its_rate_after_enough_rounds
    w = Citron::DFlash2::AdaptiveWindow.new
    11.times { w.observe_plain(0.005) }
    assert_nil w.rate
    w.observe_plain(0.005)
    assert_in_delta 200.0, w.rate, 1e-6
    w.choose([0.9,0.9],0.35)
    w.observe(2,0.006)
    assert_operator w.rate, :>, 200.0
  end

  def test_a_lone_draft_request_only_speculates
    cache = Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',slots:2)
    target = DraftTarget.new(2)
    drafter = Drafter.new(2)
    open = ->(*, **, &ready) { ready.call(target) }
    scheduler = Citron::SlotScheduler.new(2, quantum: 4)
    calls = []
    sampling = Citron::Sampling.new(temperature: 0)
    out = []
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::DraftGraph.stub(:new, ->(*, **) { drafter }) do
        Citron::DFlash2.stub(:decode, fake_speculation(calls)) do
          Citron::Vocab.stub(:eog?, ->(_,_) { false }) do
            work = ->(pause, emit) { cache.generate([1,2,3],20,sampling:sampling,seed:1,reuse:true,pause:pause,quantum:4) { |id| emit.call(id) } }
            scheduler.run(:shared, work, prepare: -> { cache.prepare(sampling,[1,2,3]) }) { |id| out << id }
          end
        end
      end
    end
    assert_equal 20, out.size
    assert_equal [false], calls
    assert_empty target.batches
    assert_empty drafter.batched_rows
  ensure
    scheduler&.close
    cache&.close
  end

  def test_scheduler_runs_one_step_for_all_waiting_requests_and_keeps_turns_fair
    scheduler = Citron::SlotScheduler.new(3, quantum: 4)
    step = Class.new do
      attr_reader :calls, :pending
      def initialize = (@calls, @pending = [], [])
      def call = (sleep 0.01; @calls << @pending.sort; @pending = [])
    end.new
    log = Queue.new
    stepper = lambda do |name|
      lambda do |pause,_|
        10.times { |i| step.pending << name; pause.call(step); log << [name,i] }
      end
    end
    turner = lambda do |pause,_|
      6.times { |i| log << [:turn,i]; pause.call }
    end
    threads = [stepper.call('a'), stepper.call('b'), turner].map do |work|
      Thread.new { scheduler.run(:same, work) { } }.tap { sleep 0.02 }
    end
    threads.each(&:join)
    # b starts within a quantum of arriving; from then on each step serves both.
    calls = step.calls
    joint = calls.index(%w[a b])
    assert joint && joint <= 5, calls.inspect
    assert_equal [%w[a b]], calls[joint..calls.rindex(%w[a b])].uniq, calls.inspect
    assert_equal 20, step.calls.sum(&:size)
    # The turn-taking request gets a turn after every quantum of steps.
    order = Array.new(log.size) { log.pop }
    turns = order.each_index.select { |i| order[i].first == :turn }
    gaps = turns.each_cons(2).map { |x,y| order[x+1...y].count { |n,_| n == 'a' } }
    assert gaps.all? { |g| g <= 4 }, "steps between turns: #{gaps.inspect}"
  ensure
    scheduler&.close
  end

  def test_a_new_request_joins_running_steps_without_waiting_a_quantum
    scheduler = Citron::SlotScheduler.new(2, quantum: 32)
    step = Class.new do
      attr_reader :calls, :pending
      def initialize = (@calls, @pending = [], [])
      def call = (sleep 0.005; @calls << @pending.sort; @pending = [])
    end.new
    stepper = lambda do |name, steps|
      lambda do |pause,_|
        steps.times { step.pending << name; pause.call(step) }
      end
    end
    a = Thread.new { scheduler.run(:same, stepper.call('a', 40)) { } }
    sleep 0.001 until step.calls.size >= 3
    b = Thread.new { scheduler.run(:same, stepper.call('b', 10)) { } }
    [a, b].each(&:join)
    calls = step.calls
    joint = calls.index(%w[a b])
    # Before, b waited for a quantum of a's steps (and then stepped alone).
    assert joint && joint <= 8, calls.inspect
    assert_equal 10, calls.count(%w[a b]), calls.inspect
    refute_includes calls, %w[b]
  ensure
    scheduler&.close
  end

  def test_client_disconnect_cancels_at_the_next_pause
    scheduler = Citron::SlotScheduler.new(1)
    reached = Queue.new
    work = lambda do |pause, out|
      100.times do |i|
        out.call(i)
        reached << i
        sleep 0.005 # GPU work
        pause.call
      end
    end
    assert_raises(Errno::EPIPE) do
      scheduler.run(:x, work) { |i| raise Errno::EPIPE if i == 2 }
    end
    assert_operator reached.size, :<, 100
    # The slot is free again.
    assert_equal :ok, scheduler.run(:x, ->(_,_) { :ok }) { }
  ensure
    scheduler&.close
  end

  # A step that raises has gone past its own handling: nothing on this thread
  # can be trusted any more, but nobody may wait for it for ever.
  def test_a_gpu_thread_that_fails_answers_every_request
    scheduler = Citron::SlotScheduler.new(2)
    died = Queue.new
    scheduler.on_death = ->(error) { died << error }
    step = Object.new
    def step.call = raise(NoMemoryError, 'device lost twice')
    ready = Queue.new
    works = [->(pause, _) { pause.call; ready << 1; sleep 0.02; pause.call(step) },
             ->(pause, _) { ready << 1; loop { pause.call; sleep 0.001 } },
             ->(_, _) { flunk 'must not run' }]
    results = nil
    _, log = capture_io do
      threads = works.map do |work|
        Thread.new do
          scheduler.run(:same, work)
        rescue StandardError => e
          e
        end
      end
      2.times { ready.pop }
      results = threads.map { |t| t.join(5)&.value }
      assert_raises(Citron::EngineError) { scheduler.run(:same, ->(_, _) { :ok }) }
    end
    assert_equal [Citron::EngineError]*3, results.map(&:class)
    assert_match(/device lost twice/, results.first.message)
    assert_match(/GPU thread citron-gpu stopped.*device lost twice/m, log)
    assert_equal 'device lost twice', died.pop.message
    assert_empty died
    assert scheduler.dead?
    assert_equal [0, 0, 0], [scheduler.processing, scheduler.queued, scheduler.cancel_all]
  ensure
    scheduler&.close
  end

  # A client that leaves as the thread fails must not wait either.
  def test_a_client_that_leaves_a_failed_gpu_thread_gets_its_own_error
    scheduler = Citron::SlotScheduler.new(1)
    step = Object.new
    def step.call = (sleep 0.05; raise 'boom')
    capture_io do
      assert_raises(IOError) do
        scheduler.run(:same, ->(pause, out) { out.call(1); pause.call(step) }) { |_| raise IOError, 'client left' }
      end
    end
  ensure
    scheduler&.close
  end

  # Moving a conversation out does not wait for one of the running requests
  # to end, whether they take turns or share steps.
  def test_maintenance_runs_at_the_next_turn_beside_full_slots
    [false, true].each do |shared|
      scheduler = Citron::SlotScheduler.new(2, quantum: 1000)
      step = Object.new
      def step.call = sleep(0.003)
      stop, turns = false, 0
      threads = Array.new(2) do
        Thread.new { scheduler.run(:same, ->(pause, _) { (turns += 1; sleep 0.003; pause.call(*(shared ? [step] : []))) until stop }) }
      end
      sleep 0.001 until turns > 10
      before = turns
      assert_equal :moved, scheduler.run(:same, ->(_, _) { :moved }, slotless: true)
      assert_operator turns-before, :<=, 6
      # It took no slot: a third request still waits.
      waiting = Thread.new { scheduler.run(:same, ->(_, _) { stop }) }
      # Seen between turns, when both hold their slots.
      states = Array.new(50) { sleep 0.001; [scheduler.processing, scheduler.queued] }
      assert_includes states, (shared ? [0, 1] : [1, 1])
      assert_equal [1], states.map(&:last).uniq
      stop = true
      assert_equal true, waiting.value
      threads.each(&:join)
    ensure
      stop = true
      scheduler&.close
    end
  end

  # Such as a GPU that is loaded again while the server closes.
  def test_a_closed_scheduler_refuses_work_at_once
    scheduler = Citron::SlotScheduler.new(1)
    scheduler.close
    assert_raises(IOError) { scheduler.run(:same, ->(_, _) { :ok }) }
  end
end
