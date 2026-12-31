require 'tmpdir'
require_relative 'generation'
require_relative 'cache_stats'
require_relative 'profile'
require_relative 'disk_tier'
require_relative 'host_memory'
require_relative 'pins'

module Citron
  # File-backed checkpoints spill to a file in TMPDIR that is unlinked as soon as
  # it is opened: they cost disk space instead of memory, and the space is
  # freed whenever the process exits. The page cache keeps recent ones warm.
  class SpillFile
    def self.open
      path = File.join(Dir.tmpdir,"citron-#{Process.pid}-#{Random.rand(1<<32).to_s(16)}")
      io = File.open(path,File::RDWR|File::CREAT|File::EXCL,0600)
      File.unlink(path)
      io
    rescue SystemCallError
      io&.close
      raise
    end

    def initialize(slot_bytes)
      @io = self.class.open
      @slot, @free, @refs = slot_bytes, [], []
    end

    # Save each state range directly, without joining a whole checkpoint in RAM.
    def store(parts)
      raise ArgumentError, 'checkpoint larger than its slot' if parts.sum(&:bytesize) > @slot
      index = @free.last || @refs.size
      pos = index*@slot
      parts.each do |data|
        raise IOError, 'short checkpoint write' unless @io.pwrite(data,pos) == data.bytesize
        pos += data.bytesize
      end
      @free.pop
      @refs[index] = 1
      index
    end

    def load(index,sizes)
      pos = index*@slot
      sizes.map do |bytes|
        data = @io.pread(bytes,pos)
        raise IOError, 'short checkpoint read' unless data.bytesize == bytes
        pos += bytes
        data
      end
    end

    # An unkeyed fork may still use a checkpoint held by the parked branch.
    def retain(index) = @refs[index] += 1
    def release(index)
      @refs[index] -= 1
      @free << index if @refs[index].zero?
    end
    def close = @io.close
  end

  # Resident sequences, one per GPU slot. The token history describes the KV
  # actually written on device, including any accepted draft tokens.
  # Checkpoints only belong to this history.
  #
  # The live slot is the one whose sequence sits at the recorded addresses
  # (region 0). @key and @checkpoints always describe the live slot; the
  # others keep theirs in @idle until activate swaps them in, which moves
  # their KV and recurrent state within VRAM rather than through host RAM.
  # Sessions that lose their slot are parked in host RAM as before.
  class PromptCache
    SPACING = 8192
    # Within FINE_WINDOW tokens of the end of a prompt, prefill also stops
    # for a checkpoint every FINE_SPACING tokens, and those (with the ends of
    # earlier prompts) stay while they are that close to the end. Harnesses
    # mostly rewrite the recent part of a conversation, so a later turn that
    # departs there rolls back at most FINE_SPACING tokens, not SPACING.
    FINE_SPACING = 2048
    FINE_WINDOW = 16_384
    # Histories kept per key among the parked sessions: one per agent that
    # shares the key (a harness stage and the subagents it runs).
    BRANCHES = 4
    MAX_CHECKPOINTS = 32
    # A checkpoint at the end of a prompt costs about as much as prefilling
    # a few dozen tokens (it reads every recurrent state back to the host).
    # Closer than this to the previous one, rolling back recomputes less.
    MIN_TAIL = 64
    # owned: the target state belongs to this entry alone (no checkpoint
    # shares it), so its strings can be reused once the entry goes.
    # layout: sizes that tie the bytes to the graphs that wrote them (for
    # entries the disk tier keeps across restarts).
    # origin: why a pin was made (Pins): :asked by a client, :parted where two
    # conversations parted, nil at a place that two of them passed.
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :owned, :layout, :origin)

    # Tokens a and b share from the start. In blocks first: one by one,
    # 100K tokens take 3 ms.
    def self.common_prefix(a, b)
      n = 0
      max = [a.size, b.size].min
      n += PREFIX_BLOCK while n + PREFIX_BLOCK <= max && a[n, PREFIX_BLOCK] == b[n, PREFIX_BLOCK]
      n += 1 while n < max && a[n] == b[n]
      n
    end

    PREFIX_BLOCK = 512

    # Whether newer continues old's conversation: it keeps at least half of old.
    def self.same_branch?(old, newer) = !old.empty? && common_prefix(old, newer)*2 >= old.size
    # Spare sets of recurrent-state strings kept for the next snapshot.
    # Filling fresh 60 MB allocations costs several times the copy itself.
    STATE_POOL = 2
    Idle = Struct.new(:key, :checkpoints, :draft)
    # A prompt that a slot reads (--hold-openings): upto is where the piece it
    # reads now ends, stops are the places that other requests wait for.
    Reading = Struct.new(:ids, :upto, :stops)
    # A new conversation copies another key's opening (#adopt) only if that
    # saves at least SHARE_MIN tokens of prefill over what it has.
    SHARE_MIN = 1024
    # With pins, prefill stops where two conversations part that share at
    # least OPENING_MIN tokens, and at the longest of SHORT_OPENINGS that two
    # have started with (#plan_opening). Longer ones are pinned at multiples
    # of SPACING, where prefill stops anyway (#maybe_pin).
    OPENING_MIN = 2048
    SHORT_OPENINGS = [2048, 4096, 6144].freeze
    # Conversations with looping are kept apart from the plain ones of the same
    # key: nothing either computes serves the other.
    def self.loop_key(key, loops) = key && loops > 1 ? "#{key}\0loop#{loops}" : key
    # The key of a request that only reads an opening to pin it: it is
    # nobody's conversation, whoever sends it.
    PIN_KEY = "\0pin".freeze
    # Keys remembered as released (#release).
    RELEASED = 4096
    # Tokens a looped request prefills before others may take the GPU: its
    # dispatches are narrow, and a whole checkpoint interval would take seconds.
    LOOP_TURN = 512
    # CITRON_SLOT_TRACE=1 logs the cost of every slot switch.
    TRACE = ENV['CITRON_SLOT_TRACE'] == '1'
    attr_reader :cached_tokens, :slots
    # How the last request's prompt was served (CacheStats::Outcome).
    attr_reader :outcome
    # Counters for every request this cache served (CacheStats).
    attr_reader :stats
    # DiskTier that keeps sessions across restarts (--cache-disk), or nil.
    attr_accessor :disk

    # batched: decoding requests in different slots share one step of the
    # GPU (Qwen4Verifier#step_batch) when they run under a SlotScheduler.
    # With a drafter, a request runs DFlash2 rounds while fewer than
    # draft_batch_min requests are decoding, and otherwise joins the batched
    # steps (one token per row), switching back once the others finish.
    # Langfix requests batch too: each row carries its own language phase.
    # loop_context: with looped (the adapter), requests run one pass unless
    # they ask for more (#generate's loops), up to this many tokens; without
    # it every request loops. The second and third pass have device state for
    # one conversation (@loop_slot), so one request loops at a time.
    # loop_draft: whether looped requests speculate when there is a drafter.
    # pins: how many shared openings to keep (Pins); 0 keeps none.
    # park_thin: before dropping a conversation for room, drop checkpoints of
    # the oldest ones (#thin).
    # hold: seconds that a new conversation waits at most for a request in
    # another slot to read the opening they share (#await_opening); 0 for none.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192,
                   storage: :ram, images: nil, slots: 1, batched: true, draft_batch_min: 2, draft_batch_adapt: false,
                   share: true, stable: nil, loop_context: nil, loop_draft: true, pins: 0, park_thin: false, hold: 0)
      # The drafter's features only reach back FINE_SPACING rows of a dispatch.
      raise ArgumentError, "stable grid must divide #{FINE_SPACING}" unless !stable || (stable.positive? && (FINE_SPACING % stable).zero?)
      # stable: a grid in tokens, or nil. With a grid, prefill stops only on it
      # (and at the prompt's end) and the cache resumes only on it, so the
      # dispatches that compute a prompt prefix, and with them the output's
      # rounding, do not depend on what was cached. Tokens past the last grid
      # point, earlier replies among them, are computed again.
      @grid = stable
      raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
      raise ArgumentError, 'parallel slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?
      raise ArgumentError, 'draft-batch-min must be at least 2' unless draft_batch_min.is_a?(Integer) && draft_batch_min >= 2
      raise ArgumentError, 'looping on request needs an adapter (--looped)' if loop_context && !looped
      raise ArgumentError, 'looping on request needs --cache-storage ram' if loop_context && storage == :file
      @loop_context = loop_context && [loop_context, capacity].min
      @loop_draft = loop_draft
      @slots = slots
      @draft_batch_min = draft_batch_min
      @draft_batch_adapt = draft_batch_adapt
      @batched = batched && slots > 1 && !ENV.key?('CITRON_SPLIT_FFN')
      @pending = []
      @state_pool = []
      reset_slots
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      @file_backed = storage == :file
      # share: copy openings across keys (#adopt).
      @share = share && !@file_backed
      @pins = Pins.new(@file_backed ? 0 : pins)
      raise ArgumentError, 'hold-openings needs --pin-prefixes and --cache-storage ram' if hold.positive? && !@pins.on?
      @hold = hold*1000.0
      @park_thin = park_thin && !@file_backed
      @released = {}
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit = sessions
      @memory = HostMemory.new(ram_mib*1024**2)
      @parked = []
      @checkpoints = {}
      @stats = CacheStats.new
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      # Not evictions: nothing is counted.
      discard(@parked.shift) until @parked.empty?
      @pins.clear
      release_graph
      @spill&.close
    end

    # The most tokens a looped request may hold; nil unless requests choose.
    attr_reader :loop_context

    # Host bytes held by checkpoints of the sequences in the slots.
    def checkpoint_bytes = @target ? @checkpoints.size*state_bytes + idle_checkpoint_bytes : 0
    private :checkpoint_bytes

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @state_pool.clear
      self.checkpoints = {}
      @idle.each { |entry| release_checkpoints(entry.checkpoints) if entry }
      reset_slots
    end

    # Slot s holds a sequence in device region @region[s]; the live one is in region 0.
    private def reset_slots
      @loop_slot = nil
      @region = (0...@slots).to_a
      @idle = Array.new(@slots)
      @busy = Array.new(@slots, false)
      @decoding = Array.new(@slots, false)
      @windows = Array.new(@slots)
      @reading = Array.new(@slots)
      @period = {}
      @last_batch = nil
      @used = Array.new(@slots, 0)
      @live = 0
      @clock = 0
    end

    private def release_checkpoints(table)
      table.each_value { |target,_| @spill.release(target.first) } if @spill
    end

    # Every request shares one recording of the graphs (sampling settings
    # are per-request host state), so any requests can share the slots.
    def configuration(_sampling, _ids) = :shared

    # Record the graphs ahead of the first generate.
    def prepare(_sampling, ids)
      bind(ids.size-1)
    end

    # Make slot s live. The previous live sequence keeps its device state in
    # the region s vacates (the drafter's ring too); its checkpoints go with it.
    def activate(slot)
      return if slot == @live || !@target
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) if TRACE
      @idle[@live] = Idle.new(@key, @checkpoints, nil)
      @target.swap_slot(@region[slot])
      @drafter&.swap_slot(@region[slot])
      @region[@live], @region[slot] = @region[slot], 0
      entry = @idle[slot] || Idle.new(nil, {}, nil)
      @idle[slot] = nil
      # Not through checkpoints=: these tables keep their own spill references.
      @key, @checkpoints = entry.key, entry.checkpoints
      if TRACE
        warn format('citron slot %d -> %d: %d live tokens, %.2f ms', @live, slot, @target.position,
                    Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)-started)
      end
      @live = slot
      # Their states differ in number and size.
      @state_pool.clear if @loop_context
    end

    # Passes that the conversation in slot s runs.
    private def loops(s) = @loop_slot && s == @loop_slot ? Qwen4Verifier::LOOPS : 1

    # Make the live slot run this many passes. Nothing of a conversation
    # with another number of passes is of use, so one is parked first. With
    # a full cache that evicts another; not the one key is about to resume.
    private def set_loops(slot, loops, key)
      return if loops == loops(slot)
      wanted, others = @parked.partition { |entry| key && entry.key == key }
      @parked = others + wanted
      park
      @target.loops = loops
      @loop_slot = loops > 1 ? slot : nil
      @state_pool.clear
      empty_slot
    end

    private def empty_slot
      @target.rewind(0, nil)
      @drafter&.rewind(nil)
      self.checkpoints = {}
      @key = nil
    end

    def busy_slots = @busy.count(true)

    # Prefer the slot that holds this conversation, then the longest shared
    # prefix, then an empty slot, then the least recently used one.
    #
    # Several slots may hold the same key: agents that share one (a stage
    # and the subagents it runs) each keep their own branch. A keyed request
    # takes the branch it shares most with, or an empty slot when even that
    # branch would lose more than half of itself (#branch?), so the other
    # agent's history stays resident.
    #
    # A conversation that its client released makes way before the others.
    #
    # A looped request always takes the slot that holds a looped
    # conversation, if there is one: only one can keep its state here.
    private def acquire(key, ids, reuse, loops = 1)
      free = (0...@slots).reject { |s| @busy[s] }
      raise 'no free slot' if free.empty?
      slot = nil
      if loops > 1 && @loop_slot
        raise LoopBusy, 'another request is looping' unless free.include?(@loop_slot)
        slot = @loop_slot
      end
      if key && !slot
        mine = free.select { |s| slot_key(s) == key && loops(s) == loops }.map { |s| [PromptCache.common_prefix(slot_tokens(s), ids), s] }
        common, slot = mine.max_by { |n, s| [n, -s] }
        if slot && reuse && branch?(slot_tokens(slot), common)
          empty = free.find { |s| slot_tokens(s).empty? }
          if empty
            slot = empty
            @stats.count(:branches)
          end
        end
      end
      if !slot && reuse && !key
        best = free.filter_map do |s|
          next unless slot_key(s).nil? && loops(s) == loops
          tokens = slot_tokens(s)
          n = 0
          n += 1 while n < tokens.size && n < ids.size && tokens[n] == ids[n]
          [n,s] if n.positive?
        end.max
        slot = best&.last
      end
      slot ||= free.find { |s| slot_tokens(s).empty? }
      slot ||= free.find { |s| @released.key?(slot_key(s)) }
      slot ||= free.min_by { |s| @used[s] }
      @busy[slot] = true
      @used[slot] = (@clock += 1)
      slot
    end

    private def slot_key(s) = s == @live ? @key : @idle[s]&.key
    private def slot_tokens(s)
      return @target.tokens if s == @live
      @slots > 1 ? @target.slot_tokens(@region[s]) : []
    end

    # Checkpoints held by sequences in idle slots share the host budget.
    private def idle_checkpoint_bytes
      return 0 unless @target
      @idle.each_with_index.sum { |entry,s| entry && !entry.checkpoints.empty? ? entry.checkpoints.size * state_bytes(loops(s)) : 0 }
    end

    # Replacing the table returns slots that no checkpoint uses any more.
    private def checkpoints=(table)
      if @spill
        live = table.values.map { |target,_| target.first }
        @checkpoints.each_value { |target,_| @spill.release(target.first) unless live.include?(target.first) }
      end
      @checkpoints = table
    end

    # Position 0 has no checkpoint: nil states reset the target.
    private def saved_state(entry)
      target, draft = entry
      return [target,draft] unless @file_backed && target
      slot, sizes, history = target
      parts = @spill.load(slot,sizes)
      draft = [draft[0],draft[1],parts.pop(draft.last)] if draft
      [[parts,history],draft]
    end

    # owned: the caller keeps the target state to itself (see Parked), so
    # it may fill recycled strings. Spilled states are always copied out
    # before this returns, so their strings go straight back to the pool.
    private def snapshot(owned: false)
      reuse = owned || @file_backed
      target = reuse && !@state_pool.empty? ? @target.snapshot(into: @state_pool.pop) : @target.snapshot
      draft = @drafter&.snapshot
      return [target,draft] unless @file_backed

      # The target and drafter share one slot. Keep the embedding history
      # and draft ring positions with the range lengths in memory.
      parts = target.first
      if draft
        first, next_pos, ranges = draft
        parts += ranges
        draft = [first,next_pos,ranges.size]
      end
      @spill ||= SpillFile.new(state_bytes)
      index = @spill.store(parts)
      recycle(target.first)
      [[index,parts.map(&:bytesize),target.last],draft]
    end

    private def recycle(states)
      return unless states.is_a?(Array) && states.all? { |part| part.is_a?(String) && !part.frozen? }
      @state_pool << states if @state_pool.size < STATE_POOL
    end

    # pause, when given, is called where this request may give the GPU to
    # another one: between prefill chunks and every few decoded tokens.
    # header: a fingerprint of what leads the prompt (reasoning effort and
    # tools), only used to explain misses (CacheStats).
    # loops: passes through the looped layers (see loop_context).
    # pin: with limit 0, read only this many tokens (down to the grid) and
    # keep them as a pin, for the conversations about to start with them; none
    # of those here gives up any of its tokens for it. Where that many cannot
    # be pinned, the prompt is read as usual. The outcome says what the pin holds.
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, pause: nil, quantum: 32, header: nil, loops: 1, pin: nil, &emit)
      raise LoopError, "cannot run #{loops} passes" unless loops == 1 || (@loop_context && loops == Qwen4Verifier::LOOPS)
      raise LoopError, "a looped prompt may have #{@loop_context} tokens" if loops > 1 && ids.size > @loop_context
      capacity = loops > 1 ? @loop_context : @capacity
      pinned = pinnable(ids, pin) if pin && limit.zero?
      ids, key = ids.first(pinned+1), PIN_KEY if pinned&.positive?
      key = PromptCache.loop_key(key, loops)
      @released.delete(key)
      stats = @stats
      busy_key = stats.begin_key(key)
      sampling = sampling.for_generation(@vocab, ids)
      bind(ids.size-1)
      graphs = @lifetime
      pin_resident(ids, pinned, loops) if pinned&.positive?
      slot = acquire(key,ids,reuse,loops)
      Profile.time('turn/activate') { activate(slot) }
      Profile.time('turn/change passes') { set_loops(slot, loops, key) }
      held = await_opening(slot, key, ids, loops, pause, graphs) if @hold.positive? && pause && reuse && !pinned&.positive?
      @target.sampling = sampling
      yield_gpu = lambda do
        next unless pause
        # Others' batched steps overwrite the features a deferred
        # injection reads; they do not make this slot live first.
        @drafter&.flush_injection
        pause.call
        # Another request's failure rebuilds the graphs and empties every slot.
        raise Stale, 'GPU state was reset by another request' unless @lifetime.equal?(graphs)
        activate(slot)
        # Penalty strengths are per request; the graphs are shared.
        @target.sampling = sampling
      end
      boundary = ids.size - 1
      # Before the slot turns to this conversation: it may hold what this one shares.
      common = shared_opening(key,ids,boundary) if @pins.on? && @share && reuse && !pinned&.positive?
      position = Profile.time('turn/select session') { select_session(key,ids,boundary,reuse,busy:busy_key,header:header) }
      opening = plan_opening(ids,boundary,common,position) if common
      Profile.time('turn/rewind') do
        unless position == @target.position
          target_state, draft_state = saved_state(@checkpoints[position])
          @target.rewind(position,target_state)
          @drafter&.rewind(draft_state)
          self.checkpoints = @checkpoints.reject { |n,_| n > position }
        end
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      outcome = @outcome
      outcome.held = held
      reading = @reading[slot] = Reading.new(ids, nil, [])
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      stats.request(@outcome, cached: @cached_tokens, computed: fresh)
      timings.cache_outcome = @outcome if timings.respond_to?(:cache_outcome=)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        if @grid
          stop = [boundary, (pos / @grid + 1) * @grid].min
        else
          stop = [boundary, (pos / SPACING + 1) * SPACING].min
          fine = (pos / FINE_SPACING + 1) * FINE_SPACING
          stop = fine if fine < stop && fine >= boundary - FINE_WINDOW
          stop = [opening, *reading.stops].select { |n| n && n > pos && n < stop }.min || stop
        end
        reading.upto = stop
        # Everything before the window falls out of the drafter's sliding
        # window. With a grid the drafter takes every token instead, so that
        # what a checkpoint saves does not depend on this prompt's length.
        window = @grid ? 0 : stop - 2048
        @drafter.rewind(nil) if @drafter && pos < window
        (pos...stop).step(loops > 1 ? LOOP_TURN : stop-pos) do |from|
          yield_gpu.call if from > pos
          Profile.time('turn/prefill') do
            @target.prefill(ids[from...(loops > 1 ? [from+LOOP_TURN,stop].min : stop)]) do |first,n|
              timings&.advance_prompt(n)
              next unless @drafter
              offset = [window-first,0].max
              retained = [n-2048,0].max
              (offset...n).step(32) do |i|
                @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
              end
            end
          end
        end
        shared = reading.stops.include?(stop) ? stop : opening
        if checkpoint?(stop, boundary, limit, shared)
          Profile.time('turn/checkpoint') { checkpoint(stop) }
          maybe_pin(stop, ids, shared) unless pinned&.positive? && shared != stop
        end
        yield_gpu.call if @target.position < boundary
      end
      if pinned&.positive?
        # Served whole from the cache, it never stopped for a checkpoint.
        checkpoint(pinned) unless @checkpoints.key?(pinned)
        pinned = 0 unless pin_live(ids.first(pinned), :asked)
        # The pin holds all of it.
        empty_slot if pinned.positive?
      end
      outcome.pinned = pinned
      if limit.zero?
        timings&.finish_prompt
        return
      end

      # No turn here: the first token follows the prompt at once, so a short
      # request answers within one turn of arriving.
      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = Profile.time('turn/first token') { @target.step(ids.last) }
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      emitted = 0
      # Every quantum tokens, at a point where no verification is pending.
      emit_token = lambda do |id|
        emit.call(id)
        yield_gpu.call if ((emitted += 1) % quantum).zero?
      end
      # A looped request decodes in turns with the others, a quantum at a
      # time: it cannot share their steps, and drafts whoever else decodes.
      if @drafter && (loops == 1 || @loop_draft)
        @drafter.inject(boundary,1,defer:true)
        draft_decode(slot,token,limit,sampling,rng,seed,graphs,pause,emit_token,emit,timings,capacity:capacity,batch:loops == 1)
      elsif @drafter
        # Without drafting, its features still reach the drafter's window,
        # which a parked or continued conversation is expected to have.
        @drafter.inject(boundary,1)
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          emit_token.call(token)
          sampling = sampling.after_token(token)
          break unless i+1 < limit
          pos = @target.position
          row = @target.step(token)
          @drafter.inject(pos,1)
          token = sampling.sample(row,rng)
        end
      elsif @batched && pause && loops == 1
        # Each step waits at a pause for the decoding requests in other
        # slots; the scheduler then runs all their steps at once (#flush)
        # and keeps turns fair itself, so there is no quantum here.
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          Profile.time('step resumes/emit') { emit.call(token) }
          sampling = sampling.after_token(token)
          break unless i+1 < limit
          row = batched_step(slot,token,sampling,graphs,pause)
          token = Profile.time('step resumes/sample') { sampling.sample(row,rng) }
        end
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          emit_token.call(token)
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue Cancelled, Stale, LoopError
      # The first two happen only at a pause, where the device state is whole
      # (or already belongs to newer graphs), the last before any work.
      raise
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    ensure
      if slot && @lifetime.equal?(graphs)
        @busy[slot] = false
        @decoding[slot] = false
        @reading[slot] = nil
      end
      stats&.end_key(key)
    end

    # Run every waiting decode step: up to 8 rows share one batched step;
    # a row left alone steps its slot by itself. Called by the scheduler on
    # the GPU thread, outside every request, before it resumes them.
    def call
      rows, @pending = @pending, []
      stale, rows = rows.partition { |row| !row.graphs.equal?(@lifetime) }
      stale.each { |row| row.error = Stale.new('GPU state was reset by another request') }
      widths = @target ? @target.batch_widths : []
      if @drafter && rows.size == @decoding.count(true) && widths.include?(rows.size)
        measure_batch(rows.size)
      else
        @last_batch = nil
      end
      rows.each_slice(8) do |group|
        group.each_slice(widths.include?(group.size) ? group.size : 1) do |chunk|
          if chunk.size == 1
            row = chunk.first
            Profile.time('step/alone') do
              activate(row.slot)
              @target.sampling = row.sampling
              pos = @target.position
              row.result = @target.step(row.token)
              @drafter&.inject(pos,1)
            end
          else
            Profile.time("step/rows #{chunk.size}") do
              regions = chunk.map { |r| @region[r.slot] }
              positions = regions.map { |r| @target.slot_position(r) } if @drafter
              results = @target.step_batch(chunk.map { |r| [@region[r.slot], r.token, r.sampling] })
              Profile.time("step/rows #{chunk.size}/draft features") { @drafter.inject_rows(regions.zip(positions)) } if @drafter
              chunk.zip(results) { |r,result| r.result = result }
            end
          end
        end
      end
    rescue StandardError => e
      # A failed dispatch may already have changed part of the device state.
      release_graph
      rows.each { |row| row.error ||= e unless row.result }
      rows.each { |row| row.error = Stale.new('GPU state was reset by another request') if row.result }
    end

    # True while a decode step waits for #call.
    def pending? = !@pending.empty?

    # Raised at a pause point when the client has gone away.
    class Cancelled < StandardError; end
    # A looped request that cannot run here, and one that has to wait for
    # another to finish. The server checks both before it queues a request.
    class LoopError < StandardError; end
    class LoopBusy < LoopError; end
    # Raised at a pause point when another request's failure released the graphs.
    class Stale < StandardError; end

    private

    Row = Struct.new(:slot, :token, :sampling, :graphs, :result, :error)

    # With this many requests or fewer, a drafter that is accepted often can
    # beat batched steps; above it one batched step always wins.
    SPECULATE_MAX = 3
    # Speculating in turns must beat batching by this factor, which covers
    # the slot switches between turns and the host work per token.
    SPECULATE_MARGIN = 1.25

    # Whether the decoding requests should share batched steps rather than
    # speculate in turns: always from draft_batch_min requests up, except
    # that two or three requests keep speculating while their drafters'
    # measured rate beats the measured rate of their batched steps. Both
    # are measured first: batched steps until their period is known, then
    # each request's drafter for its first rounds.
    def crowded?
      n = @decoding.count(true)
      return false if n < @draft_batch_min
      return true unless @draft_batch_adapt && n <= SPECULATE_MAX
      period = @period[n] or return true
      rates = @decoding.each_index.select { |s| @decoding[s] }.map { |s| @windows[s]&.rate }
      return false unless rates.all?
      rates.sum/n <= SPECULATE_MARGIN*n/period
    end

    # Time between consecutive batched steps of all n decoding requests.
    def measure_batch(n)
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      last_n, last, count = @last_batch
      if last_n == n
        # The first intervals after a switch include the switch itself.
        @period[n] = @period[n] ? 0.9*@period[n]+0.1*(now-last) : now-last if count >= 4
        @last_batch = [n,now,count+1]
      else
        @last_batch = [n,now,0]
      end
    end

    # Decode with the drafter: DFlash2 rounds while this request is the
    # only one decoding (as without slots), batched steps while others
    # decode too. The drafter stays current through the batched steps
    # (#call injects every row's features), so speculation resumes with its
    # whole context. Greedy output is the same either way.
    def draft_decode(slot, token, limit, sampling, rng, seed, graphs, pause, emit_solo, emit, timings = nil, capacity: @capacity, batch: true)
      @decoding[slot] = batch
      draft_rng = Random.new(seed ^ 0x85ebca6b)
      # Sampled requests may only stop on what precedes each proposal.
      adaptive = @windows[slot] = DFlash2::AdaptiveWindow.new(causal: !sampling.greedy_throughout?)
      stop = batch && @batched && pause ? -> { crowded? } : nil
      emitted = 0
      anchor, shown = token, false
      loop do
        unless stop&.call
          # Steps for other rows may have made another slot live, with its
          # own penalty strengths, while this one was batched.
          activate(slot)
          @target.sampling = sampling
          @last_batch = nil
          result = Profile.time('draft/speculate') do
            DFlash2.decode(@target,@drafter,@vocab,anchor,limit-emitted,capacity,8,sampling,rng,draft_rng,0.35,adaptive,
                           stop: stop, emitted_anchor: shown) do |id|
              emitted += 1
              emit_solo.call(id)
            end
          end
          @drafter.flush_injection
          timings&.record_draft(*result.values_at(0,2,3)) if timings.respond_to?(:record_draft)
          anchor, sampling = result.last
          return unless anchor
          shown = true
        end
        # Batched steps until this request decodes alone again.
        @drafter.flush_injection
        unless shown
          return if Vocab.eog?(@vocab,anchor)
          emit.call(anchor)
          emitted += 1
          shown = true
        end
        loop do
          return if emitted >= limit
          sampling = sampling.after_token(anchor)
          row = batched_step(slot,anchor,sampling,graphs,pause)
          anchor = Profile.time('step resumes/sample') { sampling.sample(row,rng) }
          return if Vocab.eog?(@vocab,anchor)
          Profile.time('step resumes/emit') { emit.call(anchor) }
          emitted += 1
          timings.record_batched if timings.respond_to?(:record_batched)
          break unless crowded?
        end
      end
    end

    # Queue this slot's next decode step and wait at a pause for #call.
    def batched_step(slot, token, sampling, graphs, pause)
      row = Row.new(slot, token, sampling, graphs)
      @pending << row
      begin
        pause.call(self)
      ensure
        # Cancelled before the step ran: drop it.
        @pending.delete(row)
      end
      raise row.error if row.error
      row.result or raise Stale, 'decode step did not run'
    end

    # Record the graphs once. They return the most candidates any request can
    # use and always apply the penalty step, so that top_k, greedy decoding and
    # penalty strengths are per-request host settings rather than a rebuild.
    def bind(prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @loop_context ? nil : @looped)
      # Looping on request needs the memory of the wider prompt schedules.
      batch = [batch, 2048].min if @loop_context
      key = [batch]
      return if key == @configuration
      # One of the graphs' tail widths comes from the prompt that records them.
      prompt_tokens = 0 if @grid
      park_all if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model,slots:@slots) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:Sampling::MAX_TOP_K,penalties:true,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens,slots:@slots,batched:@batched,
                         **(@loop_context ? {loop_context:@loop_context} : {})) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
    end

    # Before the graphs are rebuilt, keep every resident sequence in host RAM.
    def park_all
      order = (0...@slots).reject { |s| s == @live } + [@live]
      order.each do |s|
        next if slot_tokens(s).empty?
        activate(s)
        park(@session_limit)
      end
    end

    # The prefix tokens shares with ids (up to boundary), and the position
    # the cache can resume from: all of tokens if they match whole, or else
    # the last checkpoint within the shared prefix.
    def match(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      # With a grid, even a whole match resumes from a checkpoint: the rows
      # past it may come from decode steps or shorter dispatches.
      return [n,n] if n == tokens.size && !@grid
      [n, checkpoints.keys.select { |pos| pos <= n }.max || 0]
    end

    # Whether a request that shares common tokens with history starts
    # another branch: it would discard more than half of the history.
    def branch?(history, common) = !history.empty? && common*2 < history.size

    def select_session(key, ids, boundary, reuse, busy: false, header: nil)
      live = @target.tokens
      same = reuse && key == @key
      common, active = same ? match(live,@checkpoints,ids,boundary) : [0,0]
      # Another agent's branch of the same key: park it rather than overwrite it.
      fork = same && key && branch?(live, common)
      # The history this request continues, as [its size, the prefix it
      # shares with the prompt]; only to explain the outcome.
      history = [live.size, common] if same && !live.empty? && (key || common.positive?)
      shared = {}.compare_by_identity
      best = nil
      from_disk = false
      position = active
      # What the key's own conversation has to beat to be taken out for this one.
      floor = active
      if reuse
        pin = @pins.longest(ids, boundary, layout)
        pin = nil if pin && pin.tokens.size <= active
        floor = pin.tokens.size if pin
        @parked.each do |entry|
          next unless entry.key == key && same_layout?(entry)
          c, n = match(entry.tokens,entry.checkpoints,ids,boundary)
          shared[entry] = [entry.tokens.size, c]
          next if key.nil? && n*4 < entry.tokens.size
          best, position, floor = entry, n, n if n > floor
        end
        if !best && @disk
          # Not in RAM: a session the last run left on disk (--cache-disk).
          found = Profile.time('turn/disk claim') do
            @disk.claim(key, floor, layout) do |meta|
              next if meta.tokens.size >= @capacity
              c, n = match(meta.tokens,meta.checkpoints,ids,boundary)
              shared[meta] = [meta.tokens.size, c]
              n unless key.nil? && n*4 < meta.tokens.size
            end
          end
          if found
            best, position, meta = found
            shared[best] = shared[meta]
            from_disk = true
          end
        end
      end
      if best
        history = shared[best]
      elsif key && !history
        history = shared.values.max_by(&:last)
      end
      donor, from = pin, floor unless best
      if reuse && @share && !best
        # Another key's parked conversation that opens the same way.
        floor += SHARE_MIN - 1
        @parked.each do |entry|
          next if entry.key == key || !same_layout?(entry)
          common = [PromptCache.common_prefix(entry.tokens, ids), boundary].min
          n = entry.checkpoints.keys.select { |k| k <= common }.max
          donor, from, floor = entry, n, n if n && n > floor
        end
      end
      path = from_disk ? 'disk' : best ? 'parked' : donor ? (donor.equal?(pin) ? 'pin' : 'shared') : position.positive? ? 'live' : 'none'
      @outcome = explain(reuse, key, history, donor ? from : position, path, busy, header)
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        resume(best,position,keep_live:fork)
        @stats.count(:disk_restores) if from_disk
      elsif donor
        @pins.used(pin) if path == 'pin'
        @stats.count(:"#{path}_restores")
        # A copy: parking what the slot holds may thin the entry itself.
        return adopt(donor.dup, from, key, keep_live:fork)
      elsif !live.empty? && (key != @key || fork || (reuse && !key && (@grid ? common : active)*2 < live.size))
        park
      end
      @stats.count(:branches) if fork
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        self.checkpoints = {}
      end
      position
    end

    # Why the prompt was or was not served whole (CacheStats::REASONS).
    def explain(reuse, key, history, position, path, busy, header)
      key = history = nil if key&.start_with?(PIN_KEY)
      # The headers this key's recent requests had (one per branch, roughly).
      previous = @stats.swap_header(key, header)
      changed = previous && !previous.include?(header)
      return CacheStats::Outcome.new('none', 'cache_prompt_false', nil, nil, 0, nil) unless reuse
      if history
        size, common = history
        return CacheStats::Outcome.new(path, 'hit', nil, nil, 0, nil) if common == size
        reason = changed ? 'tools_or_effort_changed' : 'diverged'
        return CacheStats::Outcome.new(path, reason, common, position, [common-position,0].max, key && size-common)
      end
      reason = if busy then 'key_busy'
               elsif !key then 'no_key'
               elsif @stats.take_evicted(key) then 'evicted'
               elsif previous then changed ? 'tools_or_effort_changed' : 'diverged'
               else 'key_not_found'
               end
      # A new branch of a known key (its other branches are elsewhere).
      return CacheStats::Outcome.new(path, reason, 0, position, 0, nil) if previous && reason != 'evicted' && reason != 'key_busy'
      CacheStats::Outcome.new(path, reason, nil, nil, 0, nil)
    end

    # Start this request from the first position tokens of another key's
    # parked conversation, or of a pin, at one of its checkpoints. The entry
    # stays: its rows and states are only read, and a checkpoint's states
    # are never reused for another snapshot (only an owned entry's own end
    # state is, which no checkpoint holds).
    def adopt(entry, position, key, keep_live: false)
      park unless @target.tokens.empty? || (key && key == @key && !keep_live)
      target, draft = entry.checkpoints.fetch(position)
      Profile.time('turn/shared restore') do
        @target.transfer_kv(position, entry.kv, entry.tokens.size)
        @target.tokens.replace(entry.tokens.first(position))
        @target.rewind(position, target)
        @drafter&.rewind(draft)
      end
      self.checkpoints = entry.checkpoints.select { |n,_| n <= position }
      position
    end

    # The most tokens that ids shares with a conversation of another key,
    # parked or in a slot. Without a key every other one counts.
    def shared_opening(key, ids, boundary)
      histories = @parked.select { |entry| same_layout?(entry) && (key.nil? || entry.key != key) }.map(&:tokens)
      histories += (0...@slots).select { |s| loops(s) == loops(@live) && (key.nil? || slot_key(s) != key) }.map { |s| slot_tokens(s) }
      [histories.map { |tokens| PromptCache.common_prefix(tokens, ids) }.max || 0, boundary].min
    end

    # Where the prompt ids, served up to start, should stop to have its
    # opening pinned (#maybe_pin), nil for nowhere: where it parts from
    # another conversation (common tokens are shared), or else at the longest
    # of SHORT_OPENINGS that another one has started with too.
    def plan_opening(ids, boundary, common, start)
      common -= common % @grid if @grid
      # None with an image is pinned.
      last = ids.index(&:negative?) || boundary-1
      return (common if common <= last) if common >= OPENING_MIN && common - start >= SHARE_MIN && common < boundary
      SHORT_OPENINGS.select do |n|
        next if n - start < SHARE_MIN || n > last || n >= boundary || (@grid && n % @grid != 0)
        # Every one that it passes counts.
        @pins.shared?(ids.first(n), ids.drop(n), layout)
      end.last
    end

    # Before the prompt ids of a new conversation is read in slot: while a
    # request in another slot is still reading an opening that ids shares, and
    # the cache holds OPENING_MIN tokens less of it, wait for that one to come
    # to where they part. It pins the opening there, and this request then
    # starts from the pin like any other. Returns the milliseconds that took,
    # nil if there was nothing to wait for.
    #
    # The slot stands idle meanwhile, where it would have read the same tokens
    # by turns with the other request; so both are done sooner. Only a request
    # that waits for nothing any more is waited for (@reading), so there is
    # always one that goes on. If it fails or is cancelled, the first of those
    # that wait reads the opening and the others wait for that one. None waits
    # for longer than @hold in all.
    def await_opening(slot, key, ids, loops, pause, graphs)
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) }
      started = nil
      while (reader, position = opening_being_read(slot, key, ids, loops))
        started ||= clock.call
        break if clock.call-started >= @hold
        # The conversation that the slot held may be asked for while this waits.
        unless slot_tokens(slot).empty?
          park
          empty_slot
        end
        @drafter&.flush_injection
        reading = @reading[reader]
        reading.stops << position
        begin
          while clock.call-started < @hold && @reading[reader].equal?(reading) && slot_tokens(reader).size < position
            pause.call
            raise Stale, 'GPU state was reset by another request' unless @lifetime.equal?(graphs)
          end
        ensure
          reading.stops.delete_at(reading.stops.index(position))
        end
        activate(slot)
      end
      return unless started
      @stats.count(:opening_holds)
      clock.call-started
    end

    # The slot of a request that has yet to read what most its prompt and ids
    # share, and how many tokens those are; nil if the cache serves ids nearly
    # as many, or could not pin them. slot, the live one, is the request's own.
    def opening_being_read(slot, key, ids, loops)
      shared, reader = @reading.each_with_index.filter_map do |reading, s|
        next if s == slot || !reading&.upto || loops(s) != loops
        n = [PromptCache.common_prefix(reading.ids, ids), ids.size-1, reading.ids.size-1].min
        n -= n % @grid if @grid
        # Of the piece it is reading now, only the end can still be pinned.
        [n, -s] if n >= [OPENING_MIN, reading.upto].max && n > slot_tokens(s).size
      end.max
      return unless shared && ids.first(shared).none?(&:negative?) && pin_bytes(shared) <= budget/4 && @pins.place?(shared)
      [-reader, shared] if shared-served(key, ids) >= OPENING_MIN
    end

    # How many tokens of ids the cache serves now.
    def served(key, ids)
      boundary = ids.size-1
      mine = @parked.select { |entry| same_layout?(entry) && (@share || entry.key == key) }.map { |entry| [entry.tokens, entry.checkpoints] }
      mine << [@target.tokens, @checkpoints] if key == @key
      [@pins.longest(ids, boundary, layout)&.tokens&.size || 0, *mine.map { |tokens, points| match(tokens, points, ids, boundary).last }].max
    end

    # At a checkpoint: pin the opening up to there if it was planned, or, at
    # the multiples of SPACING, once a second conversation has come by.
    # Prefill always stops at these places, so a pin holds exactly what
    # prefilling the opening would.
    def maybe_pin(position, ids, opening)
      planned = position == opening
      return unless @pins.on? && (planned || (position % SPACING).zero?) && @checkpoints.key?(position)
      tokens = ids.first(position)
      # Two requests of one key that run at once are two agents.
      key = @key unless @stats.several?(@key)
      return unless planned || @pins.shared?(tokens, ids.drop(position), layout, key)
      pinned = pin_live(tokens, planned ? :parted : nil)
      @stats.count(:opening_pins) if planned && pinned
    end

    # How many of the first n tokens of ids to pin for a client; 0 for none.
    # Fewer than SHARE_MIN are not worth the recurrent state kept with them.
    def pinnable(ids, n)
      n = [n, ids.size-1].min
      n -= n % @grid if @grid
      @pins.on? && n >= SHARE_MIN && ids.first(n).none?(&:negative?) ? n : 0
    end

    # Pin the first n tokens of ids for a client from an idle conversation in
    # a slot, if one starts with them and has a checkpoint there.
    def pin_resident(ids, n, loops)
      tokens = ids.first(n)
      slot = (0...@slots).find do |s|
        points = s == @live ? @checkpoints : @idle[s]&.checkpoints
        !@busy[s] && loops(s) == loops && points&.key?(n) && slot_tokens(s).first(n) == tokens
      end or return
      activate(slot)
      pin_live(tokens, :asked)
    end

    # Pin tokens, which open the live conversation, from its checkpoint at
    # their end. Whether they are pinned now.
    def pin_live(tokens, origin)
      return origin == :asked ? @pins.ask(tokens, layout) : true if @pins.holds?(tokens, layout)
      return false unless origin == :asked || @pins.place?(tokens.size)
      return false if tokens.any?(&:negative?) # an image
      size = tokens.size
      bytes = pin_bytes(size)
      state = @checkpoints[size]
      return false if !state || bytes > budget/4
      kv = []
      Profile.time('turn/pin') { @target.transfer_kv(size, kv) }
      drop_pins(@pins.add(Parked.new(nil, tokens, kv, *state, {size=>state}, bytes, false, layout, origin)))
      trim_parked(Float::INFINITY, @checkpoints.size*state_bytes)
      @pins.holds?(tokens, layout)
    end

    def pin_bytes(size) = @target.kv_bytes(size) + state_bytes + size*8

    def drop_pins(gone)
      gone.each do |pin|
        @memory.released(pin.bytes)
        @stats.evicted('pin')
      end
    end

    # keep_live: park the live conversation even if it has entry's key
    # (another branch of it).
    def resume(entry,position,keep_live: false)
      park unless entry.key && entry.key == @key && !keep_live
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      @target.tokens.replace(entry.tokens.first(position))
      state = position == entry.tokens.size ? [entry.target,entry.draft] : entry.checkpoints.fetch(position)
      target,draft = saved_state(state)
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = {}
      @checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @checkpoints.each_value { |t,_| @spill.retain(t.first) } if @file_backed
      @stats.count(:restores)
    ensure
      discard(entry)
    end

    def state_bytes(loops = loops(@live))
      (@loop_context ? @target.state_bytes(loops) : @target.state_bytes) + (@drafter&.state_bytes || 0)
    end

    # Sizes a parked entry's bytes depend on; nil for stand-in targets.
    def layout
      # The grid keeps out entries computed with other dispatches; the
      # sizes and the last word, those of the other number of passes.
      [state_bytes, @target.kv_bytes(4096), *@grid, *("loop#{loops(@live)}" if @loop_slot == @live)] if @target.respond_to?(:kv_bytes)
    end

    # Whether entry was made by as many passes, on the same grid, as the live
    # slot runs: the rows and states of the others are of no use here.
    def same_layout?(entry)
      mine = layout
      mine.nil? || entry.layout.nil? || entry.layout == mine
    end

    # Write every resident conversation (most recently used first), then the
    # parked ones (newest first), to disk until the monotonic deadline; on
    # the GPU thread while the server shuts down. Returns how many were
    # written.
    def persist(disk, deadline)
      return 0 if @file_backed
      written = 0
      expired = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline }
      if @target
        (0...@slots).sort_by { |s| -@used[s] }.each do |s|
          break if expired.call
          next if @busy[s] || slot_tokens(s).empty? || @released.key?(slot_key(s))
          activate(s)
          tokens = @target.tokens
          points = @checkpoints.dup
          tip = points.delete(tokens.size)
          kv = []
          @target.transfer_kv(tokens.size, kv)
          target, draft = tip || snapshot
          points[tokens.size] = tip if tip
          bytes = @target.kv_bytes(tokens.size) + (points.size+1)*state_bytes + tokens.size*8
          written += 1 if disk.save(Parked.new(@key, tokens.dup, kv, target, draft, points, bytes, true, layout))
        end
      end
      @parked.reverse_each do |entry|
        break if expired.call
        written += 1 if entry.layout && disk.save(entry)
      end
      written
    end
    public :persist
    def parked_bytes = @parked.sum(&:bytes)

    def discard(entry)
      @memory.released(entry.bytes)
      recycle(entry.target.first) if entry.owned && entry.target.is_a?(Array) && same_layout?(entry)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    # Drop the oldest parked conversations until at most count are left and
    # they fit beside the reserved bytes and the pins. Pins go last.
    def trim_parked(count, reserved_bytes)
      full = -> { parked_bytes + reserved_bytes + @pins.bytes > budget }
      @parked.each { |entry| full.call ? thin(entry) : break } if @park_thin
      while !@parked.empty? && (@parked.size > count || full.call)
        cause = @parked.size > count ? 'count' : 'bytes'
        entry = @parked.shift
        discard(entry)
        @stats.evicted(cause, entry.key)
      end
      drop_pins([@pins.shift]) while @pins.entries.any? && full.call
    end

    # Leave entry its end, its two newest checkpoints and those of the coarse
    # grid that distance alone would keep (.thin_checkpoints): a returning
    # turn still finds its way back near the end. Each one less frees a
    # recurrent state, the bytes of some 5,000 tokens' rows.
    def thin(entry)
      bytes = entry.layout&.first or return
      # One at the end is the end state itself, and costs nothing.
      positions = entry.checkpoints.keys.sort - [entry.tokens.size]
      gone = positions - positions.last(2) - PromptCache.thin_checkpoints(positions.select { |n| (n % SPACING).zero? }, entry.tokens.size)
      return if gone.empty?
      entry.checkpoints = entry.checkpoints.except(*gone)
      entry.bytes -= gone.size*bytes
      @memory.released(gone.size*bytes)
      @stats.count(:thinned_checkpoints, gone.size)
    end

    attr_reader :memory

    # Host bytes held: parked entries, pins and the checkpoints of every slot.
    # Read from other threads too, so only approximate while a request runs.
    def held_bytes
      parked = @parked.dup.sum(&:bytes) + @pins.entries.dup.sum(&:bytes)
      parked + checkpoint_bytes
    rescue StandardError
      parked || 0
    end

    # Bytes the cache may hold now (HostMemory#budget).
    def budget = @memory.budget(held_bytes)

    # Whether the cache holds more than the host can spare now.
    def pressure? = held_bytes > budget

    # Trim parked entries to the budget, on the GPU thread (the server's
    # watcher asks for it between requests), and hand the memory back.
    # Returns the bytes trimmed away.
    def relieve
      before = held_bytes
      limit = budget
      return 0 if before <= limit
      trim_parked(Float::INFINITY, checkpoint_bytes)
      after = held_bytes
      @memory.report(before, after, limit)
      @memory.release(force: after < before)
      before - after
    end
    public :held_bytes, :budget, :memory, :pressure?, :relieve

    # The conversations of keys are finished: drop what is parked or on disk
    # of them, and remember the keys until a request uses them again, so that
    # those in a slot make way first and are not parked. On the GPU thread,
    # between turns. How many histories went, and the host bytes they held.
    def release(keys)
      keys.each do |key|
        @released.delete(key)
        @released[key] = true
      end
      @released.shift while @released.size > RELEASED
      mine, @parked = @parked.partition { |entry| keys.include?(entry.key) }
      mine.each { |entry| discard(entry) }
      @stats.count(:releases)
      {released: mine.size + (@disk ? @disk.release(keys) : 0), bytes: mine.sum(&:bytes)}
    end
    public :release

    # What the cache holds in host memory now, for metrics; read from
    # other threads, so only approximate while a request runs. There are
    # no background copies on this branch.
    def occupancy
      parked, pins = @parked.dup, @pins.entries.dup
      {parked_bytes: parked.sum(&:bytes), parked_entries: parked.size, shadow_bytes: 0, shadow_entries: 0,
       pin_bytes: pins.sum(&:bytes), pin_entries: pins.size,
       checkpoint_bytes: checkpoint_bytes, budget_bytes: budget, limit_bytes: @memory.limit, **@memory.to_h,
       **(@disk ? @disk.occupancy : {})}
    end
    public :occupancy

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero? || @released.key?(@key)
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > budget
      if @key
        # Older states of this branch go; other branches of the key stay,
        # up to BRANCHES in all.
        mine = @parked.select { |entry| entry.key == @key }
        stale = mine.select { |entry| PromptCache.same_branch?(entry.tokens, tokens) }
        stale += (mine - stale).first([mine.size - stale.size - (BRANCHES-1), 0].max)
        stale.each do |old|
          @parked.delete(old)
          discard(old)
          @stats.evicted('replaced')
        end
      end
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      kv = @file_backed ? SpillFile.open : []
      begin
        @target.transfer_kv(tokens.size,kv)
        if tip
          target,draft = tip
          @spill&.retain(target.first)
          points[tokens.size] = tip
        else
          target,draft = snapshot(owned: true)
          owned = !@file_backed
        end
        points.each_value { |state,_| @spill.retain(state.first) } if @file_backed
      rescue StandardError
        kv.close if @file_backed
        raise
      end
      @stats.parked(@key)
      @parked << Parked.new(@key,tokens.dup,kv,target,draft,points,bytes,owned,layout)
    end

    # Whether prefill saves a checkpoint where it stopped.
    def checkpoint?(stop, boundary, limit, opening = nil)
      unless @grid
        return limit.zero? || stop % FINE_SPACING == 0 || stop == opening || stop - (@checkpoints.keys.max || 0) >= MIN_TAIL
      end
      # Only grid points are resumed from: the last one before the prompt's
      # end, those near it, every SPACING tokens and an opening to pin.
      (stop % @grid).zero? &&
        (stop % SPACING == 0 || stop == opening || stop + @grid > boundary ||
         (stop % FINE_SPACING == 0 && stop >= boundary - FINE_WINDOW))
    end

    # Which checkpoints to keep when the cache is short of room: the gap
    # between neighbors may grow with their distance from the tail, to at most
    # max(SPACING, GROWTH*(tail-newer)), with position 0 as an implicit
    # checkpoint. Allowances only grow as the tail advances, so a dropped
    # position is never needed again, and rewinding d tokens re-prefills at
    # most max(SPACING, GROWTH*d) of them.
    GROWTH = 0.5
    def self.thin_checkpoints(positions, tail)
      kept = [tail]
      older = positions.select { |n| n < tail }.sort.reverse
      older.each_with_index do |n,i|
        kept << n if kept.last - (older[i+1] || 0) > [SPACING, GROWTH*(tail-kept.last)].max
      end
      kept.drop(1)
    end

    def checkpoint(position)
      kept = @checkpoints.select { |n,_| n % SPACING == 0 || n >= position - FINE_WINDOW }
      bytes = state_bytes
      if bytes > budget
        self.checkpoints = kept
        return
      end
      held = parked_bytes + idle_checkpoint_bytes + @pins.bytes
      full = -> { kept.size >= MAX_CHECKPOINTS || (kept.size+1)*bytes + held > budget }
      if full.call
        sparse = PromptCache.thin_checkpoints(kept.keys.select { |n| n % SPACING == 0 }, position)
        kept = kept.select { |n,_| sparse.include?(n) || n >= position - FINE_WINDOW }
      end
      kept.shift while !kept.empty? && full.call
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
    end
  end
end
