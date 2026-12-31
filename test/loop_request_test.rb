require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/recorded_gpu'
require_relative '../lib/citron/server'

# Looping on request: one loaded model whose requests run one pass through
# the looped layers or three.
class LoopRequestTest < Minitest::Test
  OPTIONS = {slots: 4, batched: true, batch: 2048, taps: [13,14,20,24,32], device_features: true, prompt_tokens: 0,
             penalties: true, candidates: 64}.freeze

  def recorded(**options, &work)
    RecordedGpu.open(170_000, looped: RecordedGpu::Adapter.new, loop_context: 65_536, **OPTIONS, **options, &work)
  end

  def path(device) = device.passes.last.split.drop(1).map(&:to_i)

  # The real graphs, recorded: which groups each kind of request runs, and
  # whose output reaches the next one's input.
  def test_one_recording_runs_plain_and_looped_sequences
    recorded do |v, device, groups|
      first = groups.each_index.select { |i| groups[i].pass.zero? }
      later = groups.each_index.to_a - first
      assert_equal [1,2], later.map { |i| groups[i].pass }.uniq
      coda = later.last + 1

      v.prefill((1..5000).to_a)
      v.step(1)
      assert_equal first, path(device)
      assert_equal 1, v.loops

      v.rewind(0, nil)
      v.loops = 3
      v.rewind(0, nil)
      device.submissions.clear
      v.prefill((1..1000).to_a)
      # Every group of the chain has each of these modes, or #run raises.
      assert_equal [groups.size-1], device.submissions.map(&:first).uniq
      v.step(1)
      assert_equal groups.each_index.to_a, path(device)
      (2..8).each do |width|
        v.verify([1]*width)
        assert_equal groups.each_index.to_a, path(device), "verifying #{width} rows"
        v.commit(1, defer: true)
      end
      v.flush_deferred
      v.snapshot
      assert_raises(RangeError) { v.prefill([1]*65_536) }

      # Plain requests read the first pass again, not the last one.
      v.loops = 1
      v.rewind(0, nil)
      v.verify([1,2,3])
      assert_equal first, path(device)
      assert_equal coda, first[first.index { |i| i > later.last }]
    end
  end

  def test_later_passes_hold_one_sequence_with_narrow_prefill
    recorded do |v, _, groups|
      first, later = groups.partition { |g| g.pass.zero? }
      assert_equal [4], (first - [groups.last]).map(&:slots).uniq
      assert_equal [1], later.map(&:slots).uniq
      assert_equal [128], later.map(&:prefill_rows).uniq
      assert_nil later.map(&:workspace_bytes).compact.first
      # The size of a card: four plain slots of 170K, one looped of 64K.
      used = groups.sum(&:resident_arena_bytes) + groups.filter_map(&:workspace_bytes).max
      assert_in_delta 21.8, used/2.0**30, 0.3
      assert_operator v.state_bytes(3), :>, v.state_bytes(1)
      plain = v.kv_bytes(4096)
      v.loops = 3
      assert_operator v.kv_bytes(4096), :>, plain
    end
  end

  def test_other_slots_batch_while_a_looped_sequence_is_live
    recorded do |v, device, groups|
      first = groups.each_index.select { |i| groups[i].pass.zero? }
      3.times do |slot|
        v.prefill([1]*200)
        v.swap_slot(slot+1)
      end
      v.loops = 3
      v.rewind(0, nil)
      v.prefill([2]*200)
      v.step(2)
      v.verify([1,2,3,4])
      v.commit(2, defer: true)
      device.submissions.clear
      v.step_batch([[1,5],[2,6],[3,7]])
      # The looped sequence's commit runs on its own groups, first.
      assert_equal [[groups.size-1, Citron::Qwen4VerifierGraph::COMMIT_MODES[2]], [first.size, 32]], device.submissions
      assert_equal first, path(device)
      layout = v.segment_layouts.find { |count,_| count == 3 }
      v.verify_segments((1..3).map { |region| [region,[1]*layout.last] })
      assert_equal first, path(device)
      v.commit_segments([1,1,1], defer: true)
      device.submissions.clear
      v.step(9)
      assert_equal [[first.size-1, Citron::Qwen4VerifierGraph::SEGMENT_COMMIT], [groups.size, 0]], device.submissions
      assert_equal groups.each_index.to_a, path(device)
      assert_equal 204, v.position

      # A swapped-in slot brings its own number of passes, and back.
      v.swap_slot(2)
      assert_equal [1, 202], [v.loops, v.position]
      v.step(1)
      assert_equal first, path(device)
      v.swap_slot(2)
      assert_equal [3, 204], [v.loops, v.position]
    end
  end

  def test_without_looping_on_request_the_whole_server_loops_as_before
    RecordedGpu.open(16_384, looped: RecordedGpu::Adapter.new, **OPTIONS, slots: 2, batch: 128) do |v, device, groups|
      v.prefill([1]*300)
      v.step(1)
      assert_equal groups.each_index.to_a, path(device)
      assert_empty groups.filter_map(&:handoff)
      assert_raises(ArgumentError) { v.loops = 3 }
    end
  end

  def test_tail_widths
    modes = ->(*args, **kw) { Citron::Qwen4PromptGraph.tail_modes(*args, **kw).to_h }
    # The tiles of a 2048-row server are those of a 4096-row one.
    wide = modes.(4096, 0, cached: true)
    narrow = modes.(2048, 0, cached: true)
    assert_equal wide.select { |width,_| width < 2048 }, narrow
    assert_equal 30, modes.(512, 0, cached: true, loop_tile: true)[128]
    assert_nil modes.(128, 0, cached: true, loop_tile: true)[128]
    refute modes.(512, 0, cached: true).key?(128)
  end

  # A target whose next token depends on its sequence and its passes, and
  # which checks that states and rows only come back to where they belong.
  class Target
    attr_reader :batches, :pass_tokens
    attr_accessor :sampling
    Region = Struct.new(:tokens, :rows, :loops)
    def initialize(slots)
      @regions = Array.new(slots) { Region.new([],[],1) }
      @pass_tokens, @batches = [], []
    end
    def live = @regions[0]
    def tokens = live.tokens
    def position = tokens.size
    def loops = live.loops
    def loops=(n)
      raise 'two looped sequences' if n > 1 && @regions.drop(1).any? { |r| r.loops > 1 }
      live.loops = n
    end
    def state_bytes(n = loops) = n > 1 ? 28 : 16
    def kv_bytes(n) = n*(loops > 1 ? 14 : 8)
    def snapshot(into: nil) = [loops, position]
    def slot_tokens(region) = @regions[region].tokens
    def slot_position(region) = @regions[region].tokens.size
    def region_sizes = @regions.map { |r| r.tokens.size }
    def swap_slot(region) = (@regions[0], @regions[region] = @regions[region], @regions[0])
    def draft_buffers = []
    def flush_deferred = nil
    def segment_layouts = []
    def rewind(n, state)
      raise 'state of another kind' unless n.zero? || state == [loops, n]
      tokens.slice!(n..)
      raise 'rows of another sequence' unless live.rows.first(n) == tokens
      @pass_tokens.slice!(n..) if loops > 1
    end
    def feed(ids)
      if loops > 1
        raise 'passes of another sequence' unless @pass_tokens == tokens
        @pass_tokens.concat(ids)
      end
      live.rows[position..] = ids
      tokens.concat(ids)
    end
    def prefill(ids)
      n = position
      feed(ids)
      yield n, ids.size
    end
    def transfer_kv(n, data, stored = nil)
      if stored
        raise 'rows of another kind' unless data.first == loops
        live.rows = data.drop(1).first(n)
        @pass_tokens = live.rows.dup if loops > 1
      else
        data.push(loops, *live.rows.first(n))
      end
    end
    def self.next_token(tokens, loops) = (tokens.each_with_index.sum { |t,i| t*(i+1) } + loops) % 97 + 1
    def row(region) = [Target.next_token(region.tokens, region.loops), 1.0, 0, 0.0].pack('L<eL<e')
    def step(id) = (feed([id]); row(live))
    def batch_widths = (2..8).to_a
    def step_batch(rows)
      raise 'a looped row in a batch' if rows.any? { |r,_,_| @regions[r].loops > 1 }
      @batches << rows.size
      rows.map { |r,id,_| @regions[r].tokens << id; @regions[r].rows << id; row(@regions[r]) }
    end
  end

  class Drafter
    attr_reader :next
    def initialize(slots) = @next = Array.new(slots)
    def run(**) = yield(self)
    def taps = []
    def state_bytes = 0
    def snapshot = (flush_injection; @next[0])
    def rewind(state) = (@pending = nil; @next[0] = state)
    def flush_injection = @pending = nil
    def inject(pos, n, source_row: 0, defer: false)
      raise "expects #{@next[0]}, got #{pos}" unless @next[0].nil? || @next[0] == pos
      @next[0] = pos+n
    end
    def inject_rows(rows) = rows.each { |region,pos| inject_at(region, pos) }
    def inject_at(region, pos)
      raise "region #{region} expects #{@next[region]}, got #{pos}" unless @next[region].nil? || @next[region] == pos
      @next[region] = pos+1
    end
    def swap_slot(region) = (@next[0], @next[region] = @next[region], @next[0])
  end

  def with_cache(slots, drafter: nil, **options)
    cache = Citron::PromptCache.new(nil,nil,32_768,slots:slots,looped:'adapter',loop_context:20_000,draft:(drafter && 'draft.gguf'),**options)
    target = Target.new(slots)
    open = lambda do |*, loop_context:, batch:, **, &ready|
      assert_equal 20_000, loop_context
      ready.call(target)
    end
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::DraftGraph.stub(:new, ->(*, **) { drafter }) do
        Citron::Vocab.stub(:eog?, false) { yield cache, target }
      end
    end
  ensure
    cache&.close
  end

  def new_cache(...) = Citron::Weights.stub(:loop_adapter, Object.new) { with_cache(...) }

  def warm(cache, ids, key = nil, loops: 1, limit: 0)
    out = []
    cache.generate(ids,limit,sampling:Citron::Sampling.new(temperature:0),seed:1,reuse:true,key:key,loops:loops) { |id| out << id }
    limit.zero? ? cache.cached_tokens : out
  end

  def expected(ids, limit, loops)
    sequence = ids.dup
    Array.new(limit) { sequence << Target.next_token(sequence, loops); sequence.last }
  end

  def looping(cache) = cache.residents.select { |r| r.loops > 1 }.map(&:key)

  def test_a_key_keeps_a_plain_and_a_looped_conversation
    new_cache(3) do |cache, _|
      ids = (1..40).to_a
      assert_equal expected(ids,5,1), warm(cache,ids,'S',limit:5)
      # Nothing of the plain conversation serves the looped one.
      assert_equal expected(ids,5,3), warm(cache,ids,'S',loops:3,limit:5)
      assert_equal 44, warm(cache,ids+expected(ids,5,1),'S')
      assert_equal 44, warm(cache,ids+expected(ids,5,3),'S',loops:3)
      assert_empty cache.instance_variable_get(:@parked)
      assert_equal ["S\0loop3"], looping(cache)
    end
  end

  def test_one_slot_loops_at_a_time_and_the_others_park
    new_cache(2) do |cache, _|
      a, b = (1..40).to_a, (101..150).to_a
      warm(cache,a,'A',loops:3)
      warm(cache,b,'B',loops:3)
      # B took A's slot though the other one is empty.
      assert_equal ["B\0loop3"], looping(cache)
      assert_equal ["A\0loop3"], cache.instance_variable_get(:@parked).map(&:key)
      assert_equal 1, cache.residents.count { |r| r.size.zero? }
      assert_equal 0, warm(cache,a,'P')
      assert_equal 39, warm(cache,a+[1],'A',loops:3)
      assert_equal expected(b,4,3), warm(cache,b,'B',loops:3,limit:4)
      assert_equal 39, warm(cache,a+[1],'P')
    end
  end

  def test_plain_requests_take_the_looped_slot_last
    new_cache(2) do |cache, _|
      warm(cache,(1..40).to_a,'A',loops:3)
      # The other slot, however long ago A ran.
      %w[P Q].each_with_index { |key, i| warm(cache,((i+1)*100..(i+1)*100+50).to_a,key) }
      assert_equal ["A\0loop3"], looping(cache)
      busy = cache.instance_variable_get(:@busy)
      other = cache.residents.find { |r| r.loops == 1 }.slot
      busy[other] = true
      warm(cache,(900..950).to_a,'R')
      assert_empty looping(cache)
    end
  end

  def test_requests_without_a_key_find_their_own_kind
    new_cache(3) do |cache, _|
      ids = (1..40).to_a
      warm(cache,ids)
      assert_equal 0, warm(cache,ids+[1],nil,loops:3)
      assert_equal 39, warm(cache,ids+[1])
      assert_equal 40, warm(cache,ids+[1,2],nil,loops:3)
    end
  end

  def test_a_looped_conversation_moves_out_and_leaves_a_plain_slot
    new_cache(2) do |cache, target|
      ids = (1..40).to_a
      warm(cache,ids,'A',loops:3)
      slot = cache.residents.find { |r| r.loops > 1 }
      assert cache.move_out(slot.slot,slot.key,slot.size)
      assert_empty looping(cache)
      assert_equal [1, 0], [target.loops, target.position]
      assert_equal 39, warm(cache,ids+[1],'A',loops:3)
    end
  end

  def test_pins_are_kept_for_each_kind
    new_cache(2, pins: 4) do |cache, _|
      opening = Array.new(8192) { |i| i%50 }
      2.times { |i| warm(cache,opening+[60+i]*100,"p#{i}") }
      assert_equal 8192, warm(cache,opening+[70]*100,'p2')
      3.times do |i|
        cached = warm(cache,opening+[60+i]*100,"l#{i}",loops:3)
        assert_equal(i == 2 ? 8192 : 0, cached)
      end
      assert_equal 2, cache.store.pins.size
      assert_equal 8192, warm(cache,opening+[71]*100,'p3')
    end
  end

  # Openings shorter than SPACING are pinned on their second sighting, which
  # only counts conversations with the same number of passes.
  def test_short_openings_are_pinned_for_each_kind
    new_cache(1, pins: 2) do |cache, _|
      opening = Array.new(4100) { |i| i%50 }
      pinned = -> { cache.store.pins.map { |pin| [pin.tokens.size, pin.layout.last.to_s.start_with?('loop')] } }
      start = lambda do |key, tag, loops|
        cached = warm(cache,opening+[tag]*9000,key,loops:loops)
        # Leave nothing resident or parked that opens the same way.
        warm(cache,[99]*20,'other')
        cache.store.entries.clear
        cached
      end
      assert_equal 0, start.('p0',60,1)
      assert_equal 0, start.('l0',61,3)
      assert_empty pinned.call
      assert_equal 0, start.('p1',62,1)
      assert_equal [[4096, false]], pinned.call
      assert_equal 0, start.('l1',63,3)
      assert_equal [[4096, false], [4096, true]], pinned.call
      assert_equal 4096, start.('p2',64,1)
      assert_equal 4096, start.('l2',65,3)
    end
  end

  def test_a_second_looped_request_is_refused_without_harm
    new_cache(3) do |cache, _|
      first = Fiber.new do
        cache.generate((1..9000).to_a,0,sampling:Citron::Sampling.new,seed:1,reuse:true,key:'A',pause:->(*) { Fiber.yield },loops:3)
      end
      first.resume
      assert_raises(Citron::PromptCache::LoopBusy) { warm(cache,[1,2,3],'B',loops:3) }
      assert_raises(Citron::PromptCache::LoopError) { warm(cache,[1]*20_001,'B',loops:3) }
      assert_equal 0, warm(cache,[1,2,3],'B')
      first.resume while first.alive?
      assert_equal 8999, warm(cache,(1..9001).to_a,'A',loops:3)
      assert_equal 2, warm(cache,[1,2,3,4],'B')
    end
  end

  # Changing a slot's passes parks what it holds. That must not push the
  # conversation that the request came for out of a full cache.
  def test_a_full_cache_keeps_the_conversation_a_request_comes_for
    new_cache(1, sessions: 4) do |cache, _|
      a = (1..40).to_a
      warm(cache,a,'A',loops:3)
      %w[P Q R].each_with_index { |key,i| warm(cache,(100*i+101..100*i+150).to_a,key) }
      assert_equal 39, warm(cache,a+[1],'A',loops:3)
    end
  end

  def test_looped_prefill_gives_the_gpu_away_between_checkpoints
    new_cache(2) do |cache, _|
      pauses = {1=>0, 3=>0}
      pauses.each_key do |loops|
        cache.generate((1..4097).to_a,0,sampling:Citron::Sampling.new,seed:1,reuse:true,key:'A',pause:->(*) { pauses[loops] += 1 },loops:loops)
      end
      assert_equal({1=>1, 3=>7}, pauses)
    end
  end

  # Two plain requests share batched steps while a looped one decodes in
  # turns with them, drafting all along if it may.
  def test_plain_requests_batch_beside_a_looped_one
    [true, false].each do |drafts|
      drafter, calls = Drafter.new(3), []
      new_cache(3, drafter: drafter, loop_draft: drafts) do |cache, target|
        scheduler = Citron::SlotScheduler.new(3, quantum: 4)
        speculate = lambda do |v,handle,_,anchor,limit,capacity,_,sampling,rng,_,_,_,stop: nil,emitted_anchor: false,&emit|
          calls << [v.loops, capacity, stop.nil?]
          count = 0
          give = ->(id) { emit.call(id); (count += 1) < limit }
          live = emitted_anchor ? limit.positive? : give.call(anchor)
          while live
            return [0,count,0,0,{},[anchor,sampling]] if stop&.call
            pos = v.position
            anchor = sampling.sample(v.step(anchor),rng)
            handle.inject(pos,1,defer:true)
            live = give.call(anchor)
          end
          [0,count,0,0,{},nil]
        end
        prompts = Array.new(3) { |i| Array.new(5+i) { |j| 10*i+j+1 } }
        outputs = Citron::DFlash2.stub(:decode, speculate) do
          prompts.each_with_index.map do |ids,i|
            Thread.new do
              out = []
              sampling = Citron::Sampling.new(temperature:0)
              work = ->(pause, emit) { cache.generate(ids,30,sampling:sampling,seed:1,reuse:true,key:"c#{i}",pause:pause,quantum:4,loops:i == 1 ? 3 : 1) { |id| emit.call(id) } }
              scheduler.run(:shared, work, prepare: -> { cache.prepare(sampling,ids) }) { |id| out << id }
              out
            end
          end.map(&:value)
        end
        prompts.each_with_index { |ids,i| assert_equal expected(ids,30,i == 1 ? 3 : 1), outputs[i], "conversation #{i}" }
        assert_includes target.batches, 2
        looped = calls.select { |loops,_,_| loops == 3 }
        assert_equal(drafts ? [[3, 20_000, true]] : [], looped)
        assert_equal target.region_sizes, drafter.next
      ensure
        scheduler&.close
      end
    end
  end
end
