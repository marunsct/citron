require_relative '../../lib/citron/qwen4_verifier'
require_relative '../../lib/citron/draft_graph'
require_relative '../../lib/citron/sampling'

# A target and a drafter without a model or a GPU. They keep each slot's token
# history exactly as Qwen4Verifier and DraftGraph do, raise when PromptCache
# asks for something a card would answer wrongly, and take as long as the card
# would: every call sleeps for its cost. On a VirtualClock (sim_server.rb) no
# real time passes. docs/engine-interface.md says what the methods promise.
#
# This predicts what scheduling and cache decisions do (rows per step, tokens
# read, waiting). It says nothing about the speed of a kernel: that is input.
class SimCosts
  # name => [value, where it comes from]. "measured" is a number read on an RX
  # 7900 XTX (PCIe 4.0 x16) with Qwen4-35B-A3B IQ3_XXS and the Q8_0 DFlash2
  # drafter in December 2026; "fitted" was set so that a measured number comes
  # out; "assumed" is a guess that nobody has timed.
  TABLE = {
    step_ms: [{1 => 5.0, 2 => 7.2, 3 => 8.7, 4 => 9.5}, 'measured: 200, 278, 346 and 420 tok/s in service, host work included'],
    row_ms: [0.55, 'assumed: each decode row past the fourth; a batch speculation pass pays about this per verify row'],
    prefill_ms: [{1 => 5.0, 512 => 512/3.446, 4096 => 4096/4.568}, 'measured at 1, 512 and 4096 tokens a dispatch; the widths between are interpolated (assumed)'],
    feed_token_ms: [0.025, 'fitted: per prompt token, for the drafter and the rest; a night of traffic was read at about 3,800 tok/s overall'],
    round_ms: [{[2, 4] => 14.35, [3, 2] => 13.9, [4, 2] => 15.25},
               'measured: a batch speculation round of 2, 3 and 4 requests (14 to 15 ms)'],
    draft_round_ms: [2.5, 'measured: the part of round_ms that drafts (2.4 to 2.6)'],
    acceptance: [[0.68, 0.43], 'fitted: of the first draft token and of each later one, given those before, so that batch speculation gives the 5% over ' \
                               'plain steps seen over a day (a replay of 124 requests had 0.80 and 0.64, and 9%)'],
    draft_ms: [1.75, 'measured: one forecast for one request'],
    verify_ms: [{1 => 5.0, 8 => 9.6}, 'measured at 1 and 8 rows; the widths between are interpolated (assumed)'],
    alone_ms: [0.9, 'fitted: the rest of a round of a request that decodes alone, so that it gives the measured 220 tok/s'],
    snapshot_ms: [25.0, 'measured: 18 to 32 ms to read the recurrent state back'],
    rewind_ms: [7.0, 'measured: 7 ms to write it'],
    swap_ms: [1.0, 'assumed: a slot switch, recurrent state only'],
    swap_token_ms: [0.00008, 'assumed: and per token of the longer conversation'],
    download_token_ms: [25.0/4096, 'measured: about 25 ms for the KV rows of 4096 tokens'],
    upload_token_ms: [0.2*1000/65_023, 'fitted: a parked conversation of 65,023 tokens resumed in about 0.2 s'],
    links: [[1.0, 1.5], 'assumed: transfer times of the first and the second GPU (x16 and x4), relative']
  }.freeze
  # Sizes of the recorded graphs of the same model (test/support/recorded_gpu.rb).
  STATE_BYTES = 98_373_632
  KV_TOKEN_BYTES = 11_520
  # The widths Qwen4Verifier#prefill cuts a prompt into with 4096-token batches.
  WIDTHS = [4096, 3968, 2048, 1024, 512, 256, 128, 32, 16, 8, 4, 1].freeze

  # changes: values by name, such as row_ms: 0.8.
  def initialize(**changes)
    unknown = changes.keys - TABLE.keys
    raise ArgumentError, "unknown cost #{unknown.join(', ')}" unless unknown.empty?
    @values = TABLE.transform_values(&:first).merge(changes)
    @prefill = Hash.new { |h, n| h[n] = between(@values[:prefill_ms], n) }
    @verify = Hash.new { |h, n| h[n] = between(@values[:verify_ms], n) }
  end

  def [](name) = @values.fetch(name)
  def step(rows) = rows <= 4 ? self[:step_ms].fetch(rows) : self[:step_ms].fetch(4) + (rows-4)*self[:row_ms]
  def prefill(width) = @prefill[width]
  def verify(width) = @verify[width]
  # The conditional chance that the drafter's i-th proposal is accepted.
  def accepts(i) = self[:acceptance][i] || self[:acceptance].last
  def link(gpu) = self[:links][gpu] || self[:links].last

  def self.describe = TABLE.map { |name, (value, source)| format('%-18s %s  # %s', name, value.inspect, source) }

  private

  def between(points, n)
    return points[n] if points[n]
    (a, x), (b, y) = points.sort.each_cons(2).find { |(low, _), (high, _)| n.between?(low, high) } || points.sort.last(2)
    x + (y-x)*(n-a)/(b-a)
  end
end

class SimTarget
  Region = Struct.new(:tokens, :state)
  VOCABULARY = 1_000_000

  attr_accessor :sampling
  # spent: milliseconds by kind. steps, rounds: batched steps by rows and
  # speculation rounds by layout. counts: tokens read, transfers and so on.
  attr_reader :spent, :steps, :rounds, :counts, :costs, :gpu, :slots, :capacity

  def initialize(slots, capacity, costs = SimCosts.new, gpu: 0)
    @slots, @capacity, @costs, @gpu = slots, capacity, costs, gpu
    @regions = Array.new(slots) { Region.new([], 0) }
    @spent, @steps, @rounds, @counts = Hash.new(0.0), Hash.new(0), Hash.new(0), Hash.new(0)
  end

  # The token that follows id at position: any fixed function will do, as long
  # as conversations that differ keep differing.
  def self.following(id, position) = (id*48_271 + position*69_621 + 11) % VOCABULARY

  def spend(kind, ms)
    @spent[kind] += ms
    sleep(ms/1000.0) if ms.positive?
  end

  # What a device has not finished must not be read (Qwen4Verifier raises too).
  def settled! = @pending && raise('pending verification')

  # --- one sequence, live in region 0
  def tokens = @regions[0].tokens
  def position = tokens.size
  def state_bytes(_loops = 1) = SimCosts::STATE_BYTES
  def kv_bytes(tokens) = tokens*SimCosts::KV_TOKEN_BYTES
  def loops = 1
  def draft_buffers = self

  def prefill(ids)
    settled!
    raise RangeError, 'prompt exceeds context' if position+ids.size > @capacity
    offset = 0
    SimCosts::WIDTHS.each do |width|
      while offset+width <= ids.size
        first = position
        tokens.concat(ids[offset, width])
        @regions[0].state = position
        @counts[:prefilled] += width
        spend(:prefill, @costs.prefill(width) + width*@costs[:feed_token_ms])
        yield(first, width) if block_given?
        offset += width
      end
    end
  end

  def step(id)
    settled!
    advance(0, [id])
    @steps[1] += 1
    spend(:decode_alone, @costs.step(1))
    row(id, position)
  end

  # The recurrent state is only good at the position it was saved at.
  def snapshot(into: nil)
    settled!
    @counts[:snapshots] += 1
    spend(:cache, @costs[:snapshot_ms])
    position
  end

  def rewind(position, state)
    settled!
    raise "a state saved at #{state.inspect} cannot resume at #{position}" unless (state || 0) == position
    raise "position #{position} is past the sequence" if position > self.position
    tokens.slice!(position..)
    @regions[0].state = position
    spend(:cache, @costs[:rewind_ms])
  end

  # --- several sequences
  def swap_slot(region)
    return if region.zero?
    settled!
    longer = [@regions[0], @regions[region]].map { |r| r.tokens.size }.max
    @regions[0], @regions[region] = @regions[region], @regions[0]
    @counts[:swaps] += 1
    spend(:cache, @costs[:swap_ms] + longer*@costs[:swap_token_ms])
  end

  def slot_tokens(region) = @regions[region].tokens
  def slot_position(region) = @regions[region].tokens.size
  def slot_penalty_history(_region) = nil
  def penalty_history = nil
  def batch_widths = @slots > 1 ? (2..[@slots, 8].min).to_a : []

  # rows: [[region, id, sampling], ...]
  def step_batch(rows)
    settled!
    distinct!(rows)
    raise ArgumentError, "no batch schedule for #{rows.size} rows" unless batch_widths.include?(rows.size)
    rows.each { |region, id, _| advance(region, [id]) }
    @steps[rows.size] += 1
    spend(:decode_batched, @costs.step(rows.size))
    rows.map { |region, id, _| row(id, slot_position(region)) }
  end

  # --- speculation of one sequence (DFlash2.decode)
  def verify(ids, minimum_keep: 0)
    settled!
    raise RangeError, 'verification exceeds context' if position+ids.size > @capacity
    @pending = [[0, ids]]
    spend(:decode_alone, @costs.verify(ids.size) + @costs[:alone_ms])
    rows_after(ids, position)
  end

  def commit(count, defer: false)
    (_, ids), = @pending || raise('no pending verification')
    @pending = nil
    advance(0, ids.first(count))
  end

  def flush_deferred; end

  # --- speculation of several sequences at once
  def segment_layouts = @costs[:round_ms].keys.select { |count, _| count <= @slots }

  def verify_segments(segments)
    settled!
    distinct!(segments)
    layout = [segments.size, segments.first[1].size]
    raise ArgumentError, "no segment schedule for #{layout.inspect}" unless segment_layouts.include?(layout) && segments.all? { |_, ids, _| ids.size == layout[1] }
    @rounds[layout] += 1
    @pending = segments
    spend(:decode_batched, @costs[:round_ms].fetch(layout) - @costs[:draft_round_ms])
    segments.map { |region, ids, _| rows_after(ids, slot_position(region)) }
  end

  def commit_segments(counts, defer: false)
    segments, @pending = @pending || raise('no pending segments'), nil
    segments.zip(counts) { |(region, ids, _), n| advance(region, ids.first(n)) }
  end

  # --- KV rows in host memory: a one-entry array with the number of tokens
  def transfer_kv(tokens, kv, stored_tokens = nil)
    settled!
    if stored_tokens
      raise "#{stored_tokens} tokens are stored, not the #{tokens} asked for" unless kv == [stored_tokens] && tokens <= stored_tokens
      @counts[:uploaded] += tokens
      spend(:cache, tokens*@costs[:upload_token_ms]*@costs.link(@gpu))
    else
      append_kv(0, tokens, kv)
    end
  end

  def append_kv(from, to, kv)
    raise "rows end at #{kv.first.to_i}, not at #{from}" unless kv.first.to_i == from
    raise 'rows past the sequence' if to > position
    kv.replace([to])
    @counts[:downloaded] += to-from
    spend(:cache, (to-from)*@costs[:download_token_ms]*@costs.link(@gpu))
  end

  def truncate_kv(kv, tokens) = kv.replace([[kv.first.to_i, tokens].min])

  private

  def distinct!(rows) = rows.map(&:first).uniq.size == rows.size || raise(ArgumentError, 'rows need distinct regions')

  def advance(region, ids)
    r = @regions[region]
    raise "the recurrent state of region #{region} is at #{r.state}, its tokens end at #{r.tokens.size}" unless r.state == r.tokens.size
    raise RangeError, 'input exceeds context' if r.tokens.size+ids.size > @capacity
    r.tokens.concat(ids)
    r.state = r.tokens.size
  end

  # A row of candidates (id, logit) after id, the last of position tokens.
  def row(id, position) = [SimTarget.following(id, position), 1.0].pack('L<e')
  def rows_after(ids, position) = ids.each_with_index.map { |id, i| row(id, position+i+1) }
end

# DFlash2's place in the simulation: it knows the target's next tokens and
# proposes them, wrong as often as the costs say. The lattice is the drafter's
# real format, so the engine's own code draws, judges and adapts.
class SimDrafter
  CANDIDATES = 16

  def initialize(target, seed: 0)
    @target, @costs = target, target.costs
    @rng = Random.new(seed)
    # Where each region's features end; nil after a reset (any position will do).
    @next = Array.new(target.slots)
    @logits = Hash.new do |h, (i, right)|
      p = @costs.accepts(i).clamp(0.001, 0.999)
      best = Math.log(p*(CANDIDATES-1)/(1-p))
      line = Array.new(CANDIDATES, 0.0)
      line[right ? 0 : 1] = best
      h[[i, right]] = line.pack('e*')*CANDIDATES
    end
  end

  # DraftGraph is recorded, then run once with the target's buffers.
  def self.graph(seed: 0) = Graph.new(seed)
  Graph = Struct.new(:seed) do
    def taps = []
    def run(buffers:, **) = yield(SimDrafter.new(buffers, seed: seed + buffers.gpu))
  end

  # Its ring: keys and values of 2048 positions in five layers.
  def state_bytes = 10*1024**2
  def snapshot
    flush_injection
    @next[0]
  end

  def rewind(state)
    @pending = nil
    @next[0] = state
  end

  def inject(position, count, source_row: 0, defer: false)
    raise 'unconsumed draft features' if @pending
    @pending = [position, count]
    flush_injection unless defer
  end

  def flush_injection
    position, count = @pending
    @pending = nil
    feed(0, position, count) if position
  end

  def inject_rows(rows) = rows.each { |region, position| feed(region, position, 1) }
  def inject_segments(segments) = segments.each { |region, position, count, _| feed(region, position, count) }

  # A reply that a client ends may leave features to feed, as DraftGraph knows.
  def swap_slot(region)
    flush_injection
    @next[0], @next[region] = @next[region], @next[0]
  end

  def lattice(position, anchor)
    flush_injection
    @target.spend(:decode_alone, @costs[:draft_ms])
    forecast(0, position, anchor, 8)
  end

  def lattice_segments(segments, width)
    raise 'segments overflow the forecast' if segments.size*width > 8
    flush_injection
    @target.spend(:decode_batched, @costs[:draft_round_ms])
    segments.map { |region, position, anchor| forecast(region, position, anchor, width) }
  end

  private

  def feed(region, position, count)
    raise "region #{region} expects features at #{@next[region]}, got #{position}" unless [nil, position].include?(@next[region])
    @next[region] = position+count
  end

  def forecast(region, position, anchor, width)
    raise "region #{region} drafts at #{position} with features to #{@next[region]}" unless @next[region] == position
    id = anchor
    (0...width-1).map do |i|
      id = SimTarget.following(id, position+i+1)
      right = @rng.rand < @costs.accepts(i)
      Array.new(CANDIDATES) { |n| (id+n).to_f }.pack('e*') + @logits[[i, right]]
    end.join
  end
end
