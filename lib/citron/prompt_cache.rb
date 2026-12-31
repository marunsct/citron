require_relative 'copy_draft'
require_relative 'generation'
require_relative 'session_store'
require_relative 'disk_tier'
require_relative 'profile'

module Citron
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
    MAX_CHECKPOINTS = 32
    # A checkpoint at the end of a prompt costs about as much as prefilling
    # a few dozen tokens (it reads every recurrent state back to the host).
    # Closer than this to the previous one, rolling back recomputes less.
    MIN_TAIL = 64
    # owned: the target state belongs to this entry alone (no checkpoint
    # shares it), so its strings can be reused once the entry goes.
    # layout: sizes that tie the bytes to the graphs that wrote them; every
    # replica of a server records the same graphs, so any can resume it.
    # prompt_end: tokens of its last prompt; those after are the reply.
    # origin: why a pin was made (SessionStore#pin): :asked by a client,
    # :parted where two conversations parted, nil at a place that two passed.
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :owned, :layout, :prompt_end, :origin)
    # Spare sets of recurrent-state strings kept for the next snapshot.
    # Filling fresh 60 MB allocations costs several times the copy itself.
    STATE_POOL = 2
    Idle = Struct.new(:key, :checkpoints, :draft)
    # A slot's conversation as other threads see it (#residents): chain holds
    # one hash per CHAIN_BLOCK tokens of its prefix; loops is how many passes
    # it runs (nil for one).
    Resident = Struct.new(:slot, :key, :size, :chain, :busy, :loops)
    CHAIN_BLOCK = 64
    # A background copy of a resident conversation's KV rows for tokens
    # (#sync_step). It lives in the store (SessionStore#add_shadow) until it
    # is parked or dropped.
    Shadow = Struct.new(:key, :tokens, :kv, :bytes)
    # Tokens of KV rows one background step copies: a request that arrives
    # meanwhile waits at most this long (about 25 ms).
    SYNC_TOKENS = 4096
    # Shorter conversations park in a few ms anyway.
    SYNC_MIN_TOKENS = 4096
    # A new conversation copies another key's opening (#adopt) only if that
    # saves at least SHARE_MIN tokens of prefill over what it has.
    SHARE_MIN = 1024
    # Two conversations of different keys that share at least OPENING_MIN
    # tokens: prefill stops where they part, and that opening is pinned.
    OPENING_MIN = 2048
    # Openings shorter than SPACING that are pinned once conversations of
    # two keys that go on differently have both started with them (#plan_sighted_opening).
    SMALL_OPENINGS = [2048, 4096, 6144].freeze

    # Cumulative hashes of tokens, one per whole block: equal leading
    # entries mean equal prefixes (barring hash collisions), so a router can
    # compare prompts with conversations held by other threads cheaply.
    def self.chain(tokens)
      h = 0
      (0...tokens.size/CHAIN_BLOCK).map { |i| h = [h, tokens[i*CHAIN_BLOCK, CHAIN_BLOCK]].hash }
    end
    # Tokens that two chains share, to a whole block.
    def self.common_chain(a, b) = SessionStore.common_prefix(a, b)*CHAIN_BLOCK
    # Conversations with looping are kept apart from the plain ones of the same
    # key: nothing either computes serves the other.
    def self.loop_key(key, loops) = key && loops > 1 ? "#{key}\0loop#{loops}" : key
    # Tokens a looped request prefills before others may take the GPU: its
    # dispatches are narrow, and a whole checkpoint interval would take seconds.
    LOOP_TURN = 512
    # CITRON_SLOT_TRACE=1 logs the cost of every slot switch.
    TRACE = ENV['CITRON_SLOT_TRACE'] == '1'
    attr_reader :cached_tokens, :slots
    # How the last request's prompt was served (CacheStats::Outcome).
    attr_reader :outcome

    # batched: decoding requests in different slots share one step of the
    # GPU (Qwen4Verifier#step_batch) when they run under a SlotScheduler.
    # With a drafter, a request runs DFlash2 rounds while fewer than
    # draft_batch_min requests are decoding, and otherwise joins the batched
    # steps (one token per row), switching back once the others finish.
    # Langfix requests batch too: each row carries its own language phase.
    # store: the SessionStore that parked sessions go to, shared by the
    # replicas of a server with several GPUs; by default a store of its own
    # with ram_mib and storage.
    # sync: copy idle resident conversations to the store in the background
    # (#sync_step), so that parking or moving one later costs little.
    # pins: how many shared openings to keep (#maybe_pin); 0 keeps none.
    # stable: a grid in tokens (a divisor of FINE_SPACING), or nil. With a grid,
    # prefill stops only on it (and at the prompt's end) and the cache
    # resumes only on it, so the dispatches that compute a prompt prefix, and
    # with them the output's rounding, do not depend on what was cached.
    # Tokens past the last grid point, earlier replies among them, are
    # computed again.
    # batch_speculate: with a drafter, while 2 to 4 requests decode in
    # batched steps, each drafts a block and one pass verifies all blocks
    # (Qwen4Verifier#verify_segments) instead of stepping one token each.
    # loop_context: with looped (the adapter), requests run one pass unless
    # they ask for more (#generate's loops), up to this many tokens; without
    # it every request loops. The second and third pass have device state for
    # one conversation (@loop_slot), so one request loops at a time.
    # loop_draft: whether looped requests speculate when there is a drafter.
    # protect: agents that share a key leave each other's parked history in
    # the store. A request that does not go on with an entry (#continues?)
    # copies the opening they share (#adopt) instead of taking the entry out.
    # draft_copy: with a drafter, a request that decodes alone may also draft
    # from its own conversation (CopyDraft).
    # prefill_turn: tokens of prompt to read before others may take the GPU,
    # where a checkpoint interval has more: a multiple of the prefill batch, so
    # that the dispatches are the same ones. With a grid, every grid point is
    # such a pause already.
    # hold: seconds that a new conversation waits at most for a request in
    # another slot to read the opening they share (#await_opening); 0 for none.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192,
                   storage: :ram, images: nil, slots: 1, batched: true, draft_batch_min: 2, store: nil, sync: false,
                   draft_batch_adapt: false, batch_speculate: false, pins: 0, share: true, stable: nil, draft_window: false,
                   loop_context: nil, loop_draft: true, protect: true, draft_copy: false, prefill_turn: nil, hold: 0)
      raise ArgumentError, 'draft-copy needs a drafter: add --draft FILE' if draft_copy && !draft
      # Each slot's index of its conversation, made by its first request.
      @copy_drafts = Array.new(slots) if draft_copy
      raise ArgumentError, 'prefill turn must be positive' unless prefill_turn.nil? || prefill_turn.positive?
      @prefill_turn = prefill_turn
      # The drafter's features only reach back FINE_SPACING rows of a dispatch.
      raise ArgumentError, "stable grid must divide #{FINE_SPACING}" unless !stable || (stable.positive? && (FINE_SPACING % stable).zero?)
      @grid = stable
      # With a grid, feed the drafter only a prompt's last DRAFT_WINDOW
      # tokens, as without one, instead of every token.
      @draft_window = draft_window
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
      @batch_speculate = batch_speculate
      @batched = batched && slots > 1 && !ENV.key?('CITRON_SPLIT_FFN')
      @pending = []
      @state_pool = []
      reset_slots
      @own_store = !store
      @store = store || SessionStore.new(ram_mib: ram_mib, storage: storage)
      @store.register(self)
      @file_backed = @store.file_backed
      # Spill files pack each range once, so they cannot grow a copy in place.
      @sync = sync && !@file_backed
      @pin_limit = @file_backed ? 0 : pins
      raise ArgumentError, 'hold-openings needs --pin-prefixes and --cache-storage ram' if hold.positive? && !@pin_limit.positive?
      @hold = hold*1000.0
      # share: copy openings across keys (#adopt) and pin where two parted.
      @share = share && !@file_backed
      @protect = protect && !@file_backed
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit = sessions
      # The store's list, read by tests and diagnostics; change it through the store.
      @parked = @store.entries
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      release_graph
      @store.close if @own_store
    end

    attr_reader :store
    # The most tokens a looped request may hold; nil unless requests choose.
    attr_reader :loop_context

    # Host bytes held by checkpoints of resident sequences (see SessionStore).
    def checkpoint_bytes
      return 0 unless @target
      @checkpoints.size*state_bytes + idle_checkpoint_bytes
    rescue StandardError
      0
    end

    # Those of the live slot, and those of the other slots' conversations.
    def live_checkpoint_bytes = @target ? @checkpoints.size*state_bytes : 0

    # The entry's recurrent-state strings may fill this cache's next snapshot.
    def recycle_parked(entry)
      return if @loop_context && entry.layout != layout
      recycle(entry.target.first) if entry.owned && entry.target.is_a?(Array)
    end

    # Before the GPU is given to something else: park the conversations in the
    # slots, the most recently used last so that it is the last to be dropped
    # for room, and free the GPU's memory. #load records the graphs again.
    # Runs on the GPU thread while no request does. Returns how many were
    # parked, and how many had no room in the store.
    def unload
      parked = dropped = 0
      if @target
        (0...@slots).sort_by { |s| @used[s] }.each do |s|
          size = slot_tokens(s).size
          next if size.zero? || @store.released?(slot_key(s))
          activate(s)
          if park(@session_limit)
            parked += 1
          else
            dropped += 1
            @store.stats.lost(@key, size)
          end
          # Its checkpoints would count twice while the others are parked.
          empty_slot(s)
        end
      end
      release_graph
      [parked, dropped]
    rescue StandardError
      lose_graph
      raise
    end

    private def release_graph
      @residents = [].freeze
      @chains = nil
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @state_pool.clear
      self.checkpoints = {}
      @idle.each { |entry| release_checkpoints(entry.checkpoints) if entry }
      @store&.drop_shadows(self)
      reset_slots
    end

    # After a failure: as #release_graph, but the conversations in the slots
    # were parked nowhere, which explains the next miss of each.
    private def lose_graph
      (0...@slots).each { |s| @store.stats.lost(slot_key(s), slot_tokens(s).size) } if @target
    rescue StandardError
      # The failure is what the requests must hear of.
      nil
    ensure
      release_graph
    end

    # Slot s holds a sequence in device region @region[s]; the live one is in region 0.
    private def reset_slots
      @loop_slot = nil
      @region = (0...@slots).to_a
      @idle = Array.new(@slots)
      @busy = Array.new(@slots, false)
      @decoding = Array.new(@slots, false)
      @windows = Array.new(@slots)
      @period = {}
      @last_batch = nil
      @used = Array.new(@slots, 0)
      # Per slot: the tokens its last prompt had, and that prompt while the
      # request runs; what other GPUs' caches see of the latter (#running).
      @prompt_ends = Array.new(@slots)
      @prompts = Array.new(@slots)
      @running = [].freeze
      # Per slot: the end of the piece of its prompt being read, and where in
      # it other requests wait for it to come by (#await_opening).
      @read_to = Array.new(@slots)
      @awaited = Array.new(@slots) { [] }
      # Per slot: its Shadow, and the lowest position rewritten since the
      # shadow last caught up (nil: nothing).
      @shadows = Array.new(@slots)
      @dirty = Array.new(@slots)
      # Slots whose copy stopped for want of room, until they change again.
      @full = Array.new(@slots, false)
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

    # Load the model and record the graphs before any request, so that a
    # server with several GPUs builds every replica's graphs from the same
    # input. Graphs recorded lazily take their prefill tail widths from the
    # first prompt (Qwen4PromptGraph.tail_modes), which would let replicas
    # differ in rounding. 0 keeps every aligned tail width on cached graphs.
    def load
      bind(0)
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
    private def set_loops(slot, loops, key = nil)
      return if loops == loops(slot)
      @store.evict_last(key) if key
      park
      # A copy that was not used to park belongs to the other kind too.
      take_shadow(slot)
      @target.loops = loops
      @loop_slot = loops > 1 ? slot : nil
      @state_pool.clear
      empty_slot(slot)
    end

    private def empty_slot(slot)
      @target.rewind(0, nil)
      @drafter&.rewind(nil)
      self.checkpoints = {}
      @key = nil
      @dirty[slot] = nil
      @prompt_ends[slot] = nil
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
    # A conversation that its client released makes way before those that
    # may go on.
    #
    # A looped request always takes the slot that holds a looped
    # conversation, if there is one: only one can keep its state here. Others
    # take that slot last.
    # copy: take no slot whose conversation ids does not go on with whole.
    private def acquire(key, ids, reuse, loops = 1, copy: false)
      free = (0...@slots).reject { |s| @busy[s] }
      raise 'no free slot' if free.empty?
      slot = nil
      if loops > 1 && @loop_slot
        raise LoopBusy, 'another request is looping' unless free.include?(@loop_slot)
        slot = @loop_slot
      end
      if key && !slot
        mine = free.select { |s| slot_key(s) == key && loops(s) == loops }.map { |s| [SessionStore.common_prefix(slot_tokens(s), ids), s] }
        mine.select! { |n, s| n == slot_tokens(s).size } if copy
        common, slot = mine.max_by { |n, s| [n, -s] }
        if slot && reuse && branch?(slot_tokens(slot), common, @prompt_ends[slot])
          empty = free.find { |s| slot_tokens(s).empty? }
          if empty
            slot = empty
            @store.stats.count(:branches)
          end
        end
      end
      if !slot && reuse && !key
        best = free.filter_map do |s|
          next unless slot_key(s).nil? && loops(s) == loops
          n = SessionStore.common_prefix(slot_tokens(s), ids)
          [n,s] if n.positive? && (!copy || n == slot_tokens(s).size)
        end.max
        slot = best&.last
      end
      free << free.delete(@loop_slot) if free.include?(@loop_slot)
      slot ||= free.find { |s| slot_tokens(s).empty? }
      slot ||= free.find { |s| @store.released?(slot_key(s)) }
      slot ||= free.min_by { |s| [s == @loop_slot ? 1 : 0, @used[s]] }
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
    def idle_checkpoint_bytes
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
      # Another replica may have spilled this one.
      parts = (@spill ||= @store.spill).load(slot,sizes)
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
      @spill ||= @store.spill(state_bytes)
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
    # parts: the prompt's messages (CacheMiss::Parts), for the same purpose.
    # loops: passes through the looped layers (see loop_context).
    # pin: with limit 0, read only this many tokens (down to the grid) and
    # keep them as a pin at once, for the conversations about to start with
    # them. Without room for pins the whole prompt is read as usual. Either
    # way no conversation gives up any of its tokens for it (copy below).
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, pause: nil, quantum: 32, header: nil, loops: 1, parts: nil, pin: nil, &emit)
      raise LoopError, "cannot run #{loops} passes" unless loops == 1 || (@loop_context && loops == Qwen4Verifier::LOOPS)
      raise LoopError, "a looped prompt may have #{@loop_context} tokens" if loops > 1 && ids.size > @loop_context
      capacity = loops > 1 ? @loop_context : @capacity
      key = PromptCache.loop_key(key, loops)
      copy = !pin.nil?
      pin = pin && limit.zero? ? pinnable(ids, pin) : 0
      if pin.positive?
        ids = ids.first(pin+1)
        # It is nobody's conversation, whoever asked for it.
        key = nil
      end
      forget_dropped_shadows
      @store.unrelease(key) if key
      stats = @store.stats
      busy_key = stats.begin_key(key)
      sampling = sampling.for_generation(@vocab, ids)
      bind(ids.size-1)
      graphs = @lifetime
      pin_resident(pin, ids, loops) if pin.positive?
      slot = acquire(key,ids,reuse,loops,copy:copy)
      # The router must not send another request to a slot that is taken now.
      publish
      timings.slot = slot if timings.respond_to?(:slot=)
      Profile.time('turn/activate') { activate(slot) }
      Profile.time('turn/change passes') { set_loops(slot, loops, key) }
      held = await_opening(slot, key, ids, loops, pause, graphs) if @hold.positive? && pause && reuse && !copy
      @target.sampling = sampling
      # A failure of the caller's block says nothing about the device state.
      caller_error = nil
      deliver = emit
      emit = lambda do |id|
        deliver.call(id)
      rescue StandardError => e
        caller_error = e
        raise
      end
      yield_gpu = lambda do
        next unless pause
        # Others' batched steps overwrite the features a deferred
        # injection reads; they do not make this slot live first.
        @drafter&.flush_injection
        Profile.away { pause.call }
        # Another request's failure rebuilds the graphs and empties every slot.
        raise Stale, 'GPU state was reset by another request' unless @lifetime.equal?(graphs)
        activate(slot)
        # Penalty strengths are per request; the graphs are shared.
        @target.sampling = sampling
      end
      boundary = ids.size - 1
      @rewritten = false
      @copied_back = nil
      position = Profile.time('turn/select session') { select_session(key,ids,boundary,reuse,busy:busy_key,header:header,parts:parts,copy:copy) }
      @prompt_ends[slot] = ids.size
      run_prompt(slot, ids)
      mark_dirty(slot, @rewritten ? 0 : position)
      # Other requests plan their own during this one's pauses.
      opening = pin.positive? ? pin : @opening
      outcome = @outcome
      outcome.held = held
      Profile.time('turn/rewind') do
        unless position == @target.position
          target_state, draft_state = saved_state(@checkpoints[position])
          @target.rewind(position,target_state)
          @drafter&.rewind(draft_state)
          self.checkpoints = @checkpoints.reject { |n,_| n > position }
        end
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      stats.request(@outcome, cached: @cached_tokens, computed: fresh)
      timings.cache_outcome = @outcome if timings.respond_to?(:cache_outcome=)
      timings.setup_bytes = @copied_back if timings.respond_to?(:setup_bytes=)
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
          # Where this prompt parts from another key's conversation (#maybe_pin),
          # or another request's from it.
          stop = [opening, *@awaited[slot]].select { |n| n && n > pos && n < stop }.min || stop
        end
        @read_to[slot] = stop
        # Everything before the window falls out of the drafter's sliding
        # window. With a grid the drafter takes every token instead, so that
        # what a checkpoint saves does not depend on this prompt's length,
        # unless draft_window trades that for less drafter work on long
        # prompts: a request resumed from a checkpoint then drafts from what
        # the drafter read of the earlier prompt until it reads its own.
        window = @grid && !@draft_window ? 0 : stop - 2048
        @drafter.rewind(nil) if @drafter && pos < window
        turn = loops > 1 ? LOOP_TURN : (@prefill_turn unless @grid) || stop-pos
        (pos...stop).step(turn) do |from|
          yield_gpu.call if from > pos
          Profile.time('turn/prefill') do
            @target.prefill(ids[from...[from+turn,stop].min]) do |first,n|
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
        ends = [opening, *@awaited[slot]].compact
        shared = ends.include?(stop) ? stop : ends.max
        if checkpoint?(stop, boundary, limit, shared)
          Profile.time('turn/checkpoint') { checkpoint(stop, ids, shared, asked: pin.positive? && stop == pin) }
        end
        yield_gpu.call if @target.position < boundary
      end
      if copy
        # Served whole from the cache, the prompt never stopped to be pinned.
        checkpoint(pin, ids, pin, asked: true) if pin.positive? && !@store.pinned?(ids.first(pin), layout)
        outcome.pinned = pin.positive? && @store.ask_pin(ids.first(pin), layout) ? pin : 0
      end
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
    rescue StandardError => e
      # A failed dispatch may already have changed part of the device state.
      lose_graph unless e.equal?(caller_error)
      raise
    ensure
      if slot && @lifetime.equal?(graphs)
        @busy[slot] = false
        @decoding[slot] = false
        run_prompt(slot, nil)
      end
      stats&.end_key(key)
      publish
    end

    # How many of the first n tokens of ids to pin; 0 for none. Fewer than
    # SHARE_MIN are not worth the recurrent state kept with them.
    private def pinnable(ids, n)
      n = [n, ids.size-1].min
      n -= n % @grid if @grid
      @pin_limit.positive? && n >= SHARE_MIN && ids.first(n).none?(&:negative?) ? n : 0
    end

    # Whether prefill saves a checkpoint where it stopped.
    private def checkpoint?(stop, boundary, limit, opening)
      unless @grid
        return limit.zero? || stop % FINE_SPACING == 0 || stop == opening || stop - (@checkpoints.keys.max || 0) >= MIN_TAIL
      end
      # Only grid points are resumed from: the last one before the prompt's
      # end, those near it, every SPACING tokens and a shared opening.
      (stop % @grid).zero? &&
        (stop % SPACING == 0 || stop == opening || stop + @grid > boundary ||
         (stop % FINE_SPACING == 0 && stop >= boundary - FINE_WINDOW))
    end

    # Before the prompt ids of a new conversation is read in slot: while a
    # request in another slot of this GPU is still reading an opening that ids
    # shares, and the cache holds OPENING_MIN tokens less of it, wait for that
    # one to come to where they part. It pins the opening there, and this
    # request then starts from the pin like any other. Returns the milliseconds
    # that took, nil if there was nothing to wait for.
    #
    # The slot stands idle meanwhile, where it would have read the same tokens
    # by turns with the other request; so both are done sooner. Only a request
    # that waits for nothing any more is waited for (@prompts), so there is
    # always one that goes on. If it fails or is cancelled, the first of those
    # that wait reads the opening and the others wait for that one. None waits
    # for longer than @hold in all.
    private def await_opening(slot, key, ids, loops, pause, graphs)
      started = nil
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) }
      while (reader, position = opening_being_read(slot, key, ids, loops))
        started ||= clock.call
        break if clock.call-started >= @hold
        # The conversation that the slot held may be asked for while this waits.
        unless slot_tokens(slot).empty?
          park
          empty_slot(slot)
          publish
        end
        @drafter&.flush_injection
        prompt, awaited = @prompts[reader], @awaited[reader]
        awaited << position
        begin
          while clock.call-started < @hold
            Profile.away { pause.call }
            raise Stale, 'GPU state was reset by another request' unless @lifetime.equal?(graphs)
            break unless @prompts[reader].equal?(prompt) && slot_tokens(reader).size < position
          end
        ensure
          awaited.delete_at(awaited.index(position))
        end
        activate(slot)
      end
      return unless started
      @store.stats.count(:opening_holds)
      clock.call-started
    end

    # The slot of a request that has yet to read what most its prompt and ids
    # share, and how many tokens those are; nil if the cache serves ids nearly
    # as many, or could not pin them. slot, the live one, is the request's own.
    private def opening_being_read(slot, key, ids, loops)
      boundary = ids.size-1
      return if boundary < OPENING_MIN
      shared, reader = (0...@slots).filter_map do |s|
        prompt = @prompts[s]
        next if s == slot || !prompt || !@read_to[s] || loops(s) != loops || prompt.size <= OPENING_MIN || prompt[OPENING_MIN-1] != ids[OPENING_MIN-1]
        n = [SessionStore.common_prefix(prompt, ids), boundary, prompt.size-1].min
        n -= n % @grid if @grid
        # Of the piece it is reading now, only the end can still be pinned.
        [n, -s] if n >= [OPENING_MIN, @read_to[s]].max && n > slot_tokens(s).size
      end.max
      return unless shared && ids.first(shared).none?(&:negative?)
      return unless pin_bytes(shared) <= @store.budget/4 && @store.takes_pin?(shared, @pin_limit)
      [-reader, shared] if shared-served(key, ids, boundary, shared-OPENING_MIN) >= OPENING_MIN
    end

    # Whether the cache serves ids more than least tokens already: how many
    # then, or least.
    private def served(key, ids, boundary, least)
      from = ->(tokens, checkpoints) { match(tokens, checkpoints, ids, boundary).last if tokens.size > least && tokens[least] == ids[least] }
      best = [least, (from.(@target.tokens, @checkpoints) if key == @key).to_i, @store.pin_for(ids, least, boundary, layout)&.tokens&.size.to_i].max
      _, position = @store.donor(key, best, layout, siblings: true) { |entry| from.(entry.tokens, entry.checkpoints) if @share || entry.key == key }
      position || best
    end

    # Let go of the background copies that the store dropped for room, often
    # for another GPU: it no longer counts their rows (up to 1.9 GB each).
    private def forget_dropped_shadows
      @shadows.each_with_index { |shadow, s| @shadows[s] = nil if shadow && !@store.shadow?(shadow) }
    end

    private def publish
      forget_dropped_shadows
      return @residents = [].freeze unless @target
      @chains ||= {}
      @residents = (0...@slots).map do |s|
        tokens = slot_tokens(s)
        memo = @chains[s]
        unless memo && memo[0] == tokens.size && memo[1] == tokens.last
          memo = @chains[s] = [tokens.size, tokens.last, PromptCache.chain(tokens).freeze]
        end
        Resident.new(s, slot_key(s), tokens.size, memo[2], @busy[s], loops(s)).freeze
      end.freeze
    rescue StandardError
      @residents = [].freeze
    end

    # Slot s now runs the prompt ids (nil: none).
    private def run_prompt(s, ids)
      @prompts[s] = ids
      @read_to[s] = nil
      @running = @prompts.each_with_index.filter_map { |prompt, i| [prompt, loops(i)].freeze if prompt }.freeze
    end

    # The prompts being read or answered here, as [tokens, passes]. Safe to
    # read from any thread, as #residents is.
    def running = @running || []

    # The resident conversations, as of the last start or end of a request here.
    # Safe to read from any thread: the list is replaced, never changed.
    def residents = @residents || []

    # Move the idle conversation in slot (holding key and size tokens) to
    # the store and empty the slot, so that another replica can resume it.
    # Runs on this cache's GPU thread between turns. False if the slot no
    # longer holds that conversation or it does not fit the store.
    def move_out(slot, key, size)
      return false unless @target && slot < @slots && !@busy[slot] && size.positive?
      return false unless slot_key(slot) == key && slot_tokens(slot).size == size
      @busy[slot] = true
      graphs = @lifetime
      activate(slot)
      # A request for it is why it moves.
      @store.unrelease(key) if key
      @copied = 0
      return false unless park
      copied = @copied
      empty_slot(slot)
      set_loops(slot, 1)
      @store.stats.count(:moves)
      # For the log: how many tokens' rows were already in the store.
      copied
    rescue Cancelled, Stale
      raise
    rescue StandardError
      lose_graph
      raise
    ensure
      @busy[slot] = false if graphs && @lifetime.equal?(graphs)
      publish
    end

    # Run every waiting decode step: up to 8 rows share one batched step;
    # a row left alone steps its slot by itself. Called by the scheduler on
    # the GPU thread, outside every request, before it resumes them.
    def call
      all, @pending = @pending, []
      stale, rows = all.partition { |row| !row.graphs.equal?(@lifetime) }
      stale.each { |row| row.error = Stale.new('GPU state was reset by another request') }
      speculating, rows = rows.partition { |row| row.is_a?(SpecRow) }
      # Blocks no segment layout takes decode one token in the batched steps.
      fallback = speculate_together(speculating).map do |row|
        [row, Row.new(row.slot, row.anchor, row.sampling, row.graphs)].tap { |_,plain| rows << plain }
      end
      widths = @target ? @target.batch_widths : []
      if @drafter && speculating.empty? && rows.size == @decoding.count(true) && widths.include?(rows.size)
        measure_batch(rows.size)
      else
        @last_batch = nil
      end
      rows.each_slice(8) do |group|
        group.each_slice(widths.include?(group.size) ? group.size : 1) do |chunk|
          @stepping = chunk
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
      fallback.each do |row,plain|
        @stepping = [row]
        row.result = [[Profile.time('step resumes/sample') { row.sampling.sample(plain.result,row.rng) }], row.sampling, 0, 0]
      end
    rescue StandardError => e
      # A failed dispatch may already have changed part of the device state.
      lose_graph
      # Which of the rows that shared the pass it was, nobody can tell. The
      # others lost their state to it.
      failed = @stepping ? @stepping.map(&:slot) : all.map(&:slot)
      all.each { |row| row.error ||= failed.include?(row.slot) ? e : Stale.new('GPU state was reset by another request') }
    ensure
      @stepping = nil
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
    # A batch speculation round of one request (#speculative_step): its
    # block's width, and the result [tokens, sampling, proposed, accepted],
    # the accepted draft tokens followed by the target's correction or bonus.
    # tally: a DraftTally to count the verdicts in, or nil.
    SpecRow = Struct.new(:slot, :anchor, :sampling, :rng, :draft_rng, :width, :graphs, :tally, :result, :error)

    # The block width of a batch speculation round for this slot, or nil
    # when its decoding requests do not fill a segment layout.
    def speculation_width(slot)
      return unless @batch_speculate && @drafter
      layouts = @target.segment_layouts
      if layouts.empty?
        warn 'citron: --batch-speculate has no segment schedules on this graph; decoding one token per batched step' unless @speculation_warned
        @speculation_warned = true
        return
      end
      n = @decoding.count(true)
      _, width = layouts.find { |count,_| count == n }
      width if width && @target.slot_position(@region[slot]) + width <= @capacity
    end

    # Queue one round and wait at a pause for #call; sampling is already
    # past the anchor, as for #batched_step.
    def speculative_step(slot, anchor, sampling, rng, draft_rng, width, graphs, pause, tally = nil)
      row = SpecRow.new(slot, anchor, sampling, rng, draft_rng, width, graphs, tally)
      @pending << row
      begin
        pause.call(self)
      ensure
        @pending.delete(row)
      end
      raise row.error if row.error
      row.result or raise Stale, 'speculation round did not run'
    end

    # Run the rounds of #speculative_step in segment layouts of equal
    # width; returns the rows no layout takes.
    def speculate_together(rows)
      layouts = rows.empty? ? [] : @target.segment_layouts
      rows.group_by(&:width).flat_map do |width,group|
        counts = layouts.filter_map { |count,w| count if w == width }.sort.reverse
        left = group
        counts.each do |count|
          left.each_slice(count).select { |chunk| chunk.size == count }.each { |chunk| speculate_round(chunk,width) }
          left = left.size % count == 0 ? [] : left.last(left.size % count)
        end
        left
      end
    end

    # One verification pass for the drafted blocks of several requests:
    # each slot's drafter proposes width-1 tokens after its anchor, the
    # target verifies every block in one pass, and each request keeps its
    # accepted prefix as DFlash2.decode would.
    def speculate_round(rows, width)
      @stepping = rows
      Profile.time("speculate #{rows.size}x#{width}") { speculate_blocks(rows,width) }
    end

    def speculate_blocks(rows, width)
      regions = rows.map { |row| @region[row.slot] }
      positions = regions.map { |region| @target.slot_position(region) }
      traces = rows.map { |row| [] if row.tally }
      proposals = Profile.time("speculate #{rows.size}x#{width}/draft") do
        # One forecast drafts every request's block, each from its own ring.
        lattices = @drafter.lattice_segments(rows.zip(regions,positions).map { |row,region,pos| [region,pos,row.anchor] },width)
        rows.zip(regions,lattices,traces).map do |row,region,raw,trace|
          history = @target.slot_penalty_history(region) if row.sampling.penalties?
          DFlash2.propose_lattice(raw,row.anchor,width,row.sampling,row.draft_rng,0.0,nil,history:history,**(trace ? {trace: trace} : {}))
        end
      end
      blocks = rows.zip(proposals).map do |row,props|
        block = [row.anchor] + props.map(&:first)
        # Short blocks repeat their last input; only real proposals count.
        block + [block.last]*(width-block.size)
      end
      verified = Profile.time("speculate #{rows.size}x#{width}/verify") do
        @target.verify_segments(rows.zip(regions,blocks).map { |row,region,block| [region,block,row.sampling] })
      end
      decided = rows.zip(proposals,verified).map do |row,props,out|
        DFlash2.accept(props,out.first(1+props.size),row.sampling,row.rng)
      end
      counts = decided.map { |good,_,_| 1+good }
      # The commit runs with the next target pass.
      Profile.time("speculate #{rows.size}x#{width}/commit") { @target.commit_segments(counts,defer:true) }
      Profile.time("speculate #{rows.size}x#{width}/draft features") do
        @drafter.inject_segments(regions.each_with_index.map { |region,s| [region,positions[s],counts[s],s*width] })
      end
      rows.zip(proposals,decided,traces).each do |row,props,(good,next_id,sampling),trace|
        row.tally&.judge(trace,props.size,good)
        row.result = [props.first(good).map(&:first) + [next_id], sampling, props.size, good]
      end
    end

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
      tally = timings.draft_tally if timings.respond_to?(:draft_tally)
      copy = (@copy_drafts[slot] ||= CopyDraft.new).start(@target.tokens) if @copy_drafts
      extras = {tally: tally, copy: copy}.compact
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
                           stop: stop, emitted_anchor: shown, **extras) do |id|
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
          if (width = speculation_width(slot))
            tokens, sampling, proposed, good = speculative_step(slot,anchor,sampling,rng,draft_rng,width,graphs,pause,tally)
            timings.record_draft(1,proposed,good) if proposed.positive? && timings.respond_to?(:record_draft)
            tokens.each do |id|
              return if Vocab.eog?(@vocab,id)
              Profile.time('step resumes/emit') { emit.call(id) }
              emitted += 1
              # A speculation round is shared with other requests too.
              timings.record_batched if timings.respond_to?(:record_batched)
              return if emitted >= limit
            end
            anchor = tokens.last
            break unless crowded?
            next
          end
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
      n = [SessionStore.common_prefix(tokens, ids), boundary].min
      # With a grid, even a whole match resumes from a checkpoint: the rows
      # past it may come from decode steps or shorter dispatches.
      return [n,n] if n == tokens.size && !@grid
      [n, checkpoints.keys.select { |pos| pos <= n }.max || 0]
    end

    # Whether a request that shares common tokens with history starts
    # another branch: it would discard more than half of the history, and not
    # just its reply. prompt_end: tokens of its last prompt, nil if unknown.
    def branch?(history, common, prompt_end = nil) = !history.empty? && common*2 < history.size && !whole_prompt?(common, prompt_end)

    # A request's own last token is always read again, so a repeat of the
    # prompt shares one less.
    def whole_prompt?(common, prompt_end) = !!prompt_end && common >= prompt_end-1

    # copy: every conversation that holds more than ids shares with it stays
    # as it is: one in the store is copied from, the live one is parked.
    def select_session(key, ids, boundary, reuse, busy: false, header: nil, parts: nil, copy: false)
      live = @target.tokens
      same = reuse && key == @key
      common, active = same ? match(live,@checkpoints,ids,boundary) : [0,0]
      # Another agent's branch of the same key: park it rather than overwrite it.
      fork = copy ? key == @key && common < live.size : same && key && branch?(live, common, @prompt_ends[@live])
      # The history this request continues (CacheMiss::History); only to
      # explain the outcome.
      history = CacheMiss::History.new(live, common, @checkpoints, @prompt_ends[@live]) if same && !live.empty? && (key || common.positive?)
      held = ->(entry, c) { CacheMiss::History.new(entry.tokens, c, entry.checkpoints, entry.prompt_end) }
      shared = {}.compare_by_identity
      best = nil
      position = active
      @store.restore_pins(layout, @pin_limit) if @store.disk && @pin_limit.positive?
      pin = @store.pin_for(ids, active, boundary, layout) if reuse && @pin_limit.positive?
      from_disk = false
      if reuse
        # A parked session must beat the pin to be taken out of the store.
        floor = pin ? pin.tokens.size : active
        best, position = @store.claim(key, floor, layout) do |entry|
          c, n = match(entry.tokens,entry.checkpoints,ids,boundary)
          shared[entry] = held.(entry, c)
          n unless copy ? c < entry.tokens.size : spare?(key, entry, c, n, ids, parts)
        end
        position ||= active
        if !best && @store.disk
          # Not in RAM: an entry the last run left on disk (--cache-disk).
          floor = pin ? pin.tokens.size : active
          found = Profile.time('turn/disk claim') do
            @store.disk.claim(key, floor, layout) do |meta|
              next if meta.tokens.size >= @capacity
              c, n = match(meta.tokens,meta.checkpoints,ids,boundary)
              shared[meta] = held.(meta, c)
              n unless copy ? c < meta.tokens.size : spare?(key, meta, c, n, ids, parts)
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
        history = shared.values.max_by(&:common)
      end
      @opening = nil
      donor = nil
      siblings = @protect && !key.nil?
      if reuse && (@share || siblings || copy) && !best
        # Another key's conversation that opens the same way, or another
        # agent's of this key.
        start = [pin ? pin.tokens.size : 0, position].max
        opening = 0
        least = start + SHARE_MIN - 1
        donor, from = @store.donor(key, least, layout, siblings: siblings || copy) do |entry|
          next unless @share || entry.key == key
          # Of no use to copy from or to plan an opening by. Most entries go
          # here, when this conversation goes on past what it shares with them.
          next if entry.tokens.size <= least || entry.tokens[least] != ids[least]
          # Not common, which says below whether the live one is continued.
          match = [SessionStore.common_prefix(entry.tokens, ids), boundary].min
          # The conversation this request goes on with was #claim's to take.
          next if entry.key == key && !copy && continues?(entry, match, ids, parts)
          opening = match if match > opening
          entry.checkpoints.keys.select { |n| n <= match }.max
        end
        if !donor && siblings && (found = sibling_on_disk(key, ids, boundary, least, shared, parts))
          donor, from = found
          from_disk = true
        end
        start = from if donor
        if @share
          plan_opening(key, ids, boundary, [opening, resident_opening(key, ids, boundary)].max, start)
          plan_sighted_opening(ids, boundary, start)
        end
      end
      path = from_disk ? 'disk' : best ? 'parked' : donor ? 'shared' : pin ? 'pin' : position.positive? ? 'live' : 'none'
      from = donor ? from : pin && !best ? pin.tokens.size : position
      @outcome = explain(reuse, key, history, from, path, busy, header)
      if reuse
        begin
          # What the slot itself held is lost to this request only where the
          # slot turns to another conversation.
          again = held_elsewhere(ids, boundary, from, live: key != @key || fork)
          blame(@outcome, key, ids, boundary, history, from, again, parts)
        rescue StandardError => e
          # An error here would cost every slot its state.
          warn "citron: could not explain a cache miss: #{e.message}"
        end
      end
      @store.stats.count(:branches) if fork || (key && donor && donor.key == key)
      if from_disk
        @store.stats.count(:disk_restores)
        # An eviction that wrote it there lost nothing.
        @store.stats.take_evicted_tokens(key)
      end
      if best
        # Every row is uploaded again, even those the slot already held.
        @rewritten = true
        resume(best,position,keep_live:fork)
      elsif donor
        @rewritten = true
        return adopt(donor, from, key, keep_live:fork)
      elsif pin
        @rewritten = true
        return restore_pin(pin, key, active, keep_live:fork)
      elsif !live.empty? && (key != @key || fork || (reuse && !key && (@grid ? common : active)*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        self.checkpoints = {}
      end
      position
    end

    # Whether a request that shares common tokens with a stored history
    # (held), and could resume it at position, leaves it to its own
    # conversation.
    def spare?(key, held, common, position, ids, parts)
      key.nil? ? position*4 < held.tokens.size : @protect && !continues?(held, common, ids, parts)
    end

    # Whether the prompt ids, which shares common tokens with a stored history
    # of its key (held), goes on with that conversation rather than being
    # another agent's. By size alone (SessionStore.continued?) it does not when
    # a long reply was sent back without its reasoning, or when the harness cut
    # or summed up old turns; nobody else would ever come for such a history.
    # So it does too if it holds all of the last prompt, or one of the replies.
    def continues?(held, common, ids, parts)
      SessionStore.continued?(held.tokens.size, common) || whole_prompt?(common, held.prompt_end) || !!parts&.reply_within?(ids, common)
    end

    # Another agent's history of key that the disk tier holds, opening the
    # same way past min. It moves to RAM, where this request copies the
    # opening and its own agent finds the rest. Returns it with the
    # checkpoint to start from, or nil.
    def sibling_on_disk(key, ids, boundary, min, shared, parts)
      return unless @store.disk && @session_limit > 1
      budget = @store.budget
      entry, position, meta = Profile.time('turn/disk claim') do
        @store.disk.claim(key, min, layout) do |found|
          next if found.bytes.to_i > budget
          common = [SessionStore.common_prefix(found.tokens, ids), boundary].min
          next if continues?(found, common, ids, parts)
          shared[found] = CacheMiss::History.new(found.tokens, common, found.checkpoints, found.prompt_end)
          found.checkpoints.keys.select { |n| n <= common }.max
        end
      end
      return unless entry
      shared[entry] = shared[meta]
      @store.make_room(key, @session_limit-2, entry.bytes, self, entry.tokens)
      # A copy: once it is in the store another thread may thin it.
      copy = entry.dup
      @store.add(entry)
      [copy, position]
    end

    # Why the prompt was or was not served whole (CacheStats::REASONS).
    def explain(reuse, key, history, position, path, busy, header)
      stats = @store.stats
      # The headers this key's recent requests had (one per branch, roughly).
      previous = stats.swap_header(key, header)
      changed = previous && !previous.include?(header)
      return CacheStats::Outcome.new('none', 'cache_prompt_false', nil, nil, 0, nil) unless reuse
      if history
        size, common = history.size, history.common
        return CacheStats::Outcome.new(path, 'hit', nil, nil, 0, nil, size) if common == size
        reason = changed ? 'tools_or_effort_changed' : 'diverged'
        return CacheStats::Outcome.new(path, reason, common, position, [common-position,0].max, key && size-common, size)
      end
      reason = if busy then 'key_busy'
               elsif !key then 'no_key'
               elsif stats.take_evicted(key) then 'evicted'
               elsif previous then changed ? 'tools_or_effort_changed' : 'diverged'
               else 'key_not_found'
               end
      # A new branch of a known key (its other branches are elsewhere).
      return CacheStats::Outcome.new(path, reason, 0, position, 0, nil) if previous && reason != 'evicted' && reason != 'key_busy'
      CacheStats::Outcome.new(path, reason, nil, nil, 0, nil)
    end

    # Say in outcome what changed and what that cost: the tokens from
    # position, where this request starts, to where it would have started
    # had nothing changed. again: tokens another slot holds past position.
    def blame(outcome, key, ids, boundary, history, position, again, parts)
      cause, part = 'none', nil
      # Where the cache could have started, of the first n tokens of history.
      start = ->(n) { @grid ? history.checkpoints.keys.select { |at| at <= n }.max || 0 : n }
      whole = position
      # Another slot may hold what the key's request was compared with before
      # it got an empty one.
      near = resident_history(key, ids, boundary) if key && !%w[hit key_busy].include?(outcome.reason)
      history = near if near && near.common > (history&.common || -1)
      outcome.history = history&.size
      if outcome.reason == 'hit'
        nil
      elsif history
        # Without messages to compare, only a prompt that shares little counts
        # as another conversation.
        other = parts ? !SessionStore.continued?(history.size, history.common) : branch?(history.tokens, history.common)
        cause, part = CacheMiss.divergence(ids, history, parts, other)
        if cause == 'new_branch' && (evicted = @store.stats.take_evicted_tokens(key))
          # Its own history went; it was compared with another agent's.
          cause, part, whole = 'evicted', nil, [evicted, boundary].min
        elsif cause == 'new_branch'
          cause = 'new_key' unless key
          whole = start.(history.common)
        elsif cause != 'none'
          whole = start.([history.size, boundary].min)
        end
        @store.stats.texts&.add(key, cause, part, history, ids) unless %w[none evicted].include?(cause)
      else
        cause = case outcome.reason
                when 'key_busy', 'evicted' then outcome.reason
                when 'tools_or_effort_changed', 'diverged' then 'new_branch'
                else 'new_key'
                end
        whole = [@store.stats.take_evicted_tokens(key) || 0, boundary].min if cause == 'evicted'
        whole = position + again if cause == 'key_busy'
      end
      outcome.cause, outcome.part, outcome.lost = cause, part, [whole-position, 0].max
    end

    # The idle conversation of key in another slot that shares most with ids.
    def resident_history(key, ids, boundary)
      (0...@slots).filter_map do |s|
        next if s == @live || @busy[s] || slot_key(s) != key || slot_tokens(s).empty?
        tokens = slot_tokens(s)
        CacheMiss::History.new(tokens, [SessionStore.common_prefix(tokens, ids), boundary].min, @idle[s].checkpoints, @prompt_ends[s])
      end.max_by(&:common)
    end

    # Count the tokens past position (at least SHARE_MIN, or copying them would
    # not pay) that this prompt shares with a conversation in another slot of
    # any GPU: held there, or being computed by a request that runs there.
    # live: count what this slot held too. Returns how many.
    def held_elsewhere(ids, boundary, position, live:)
      most, holder = position + SHARE_MIN - 1, nil
      return 0 if most >= boundary
      consider = lambda do |tokens, where|
        next if tokens.size <= most || tokens[most] != ids[most]
        n = [SessionStore.common_prefix(tokens, ids), boundary].min
        most, holder = n, where if n > most
      end
      (0...@slots).each do |s|
        next if (s == @live && !live) || loops(s) != loops(@live)
        running = @prompts[s]
        consider.call(slot_tokens(s), running ? 'same_gpu_busy' : 'same_gpu_idle')
        consider.call(running, 'same_gpu_busy') if running
      end
      others = @store.members.reject { |cache| cache.equal?(self) || !cache.respond_to?(:running) }
      unless others.empty?
        chain = PromptCache.chain(ids)
        others.each do |cache|
          cache.running.each { |tokens, passes| consider.call(tokens, 'other_gpu') if passes == loops(@live) }
          cache.residents.each do |r|
            next if (r.loops || 1) != loops(@live) || r.size <= most
            n = [PromptCache.common_chain(chain, r.chain), boundary].min
            most, holder = n, 'other_gpu' if n > most
          end
        end
      end
      return 0 unless holder
      @store.stats.duplicated(holder, most-position)
      most-position
    end

    # Start this request from the first position tokens of a parked
    # conversation that is not its own (SessionStore#donor: another key's, or
    # another agent's of the same key), at one of its checkpoints.
    # The entry stays in the store: its rows and states are only read, and
    # a checkpoint's states are never reused for another snapshot (only an
    # owned entry's own end state is, which no checkpoint holds).
    def adopt(entry, position, key, keep_live: false)
      park unless @target.tokens.empty? || (key && key == @key && !keep_live)
      target, draft = entry.checkpoints.fetch(position)
      Profile.time('turn/shared restore') do
        @target.transfer_kv(position, entry.kv, entry.tokens.size)
        copied_back(position)
        @target.tokens.replace(entry.tokens.first(position))
        @target.rewind(position, target)
        @drafter&.rewind(draft)
      end
      @store.stats.count(:shared_restores)
      self.checkpoints = entry.checkpoints.select { |n,_| n <= position }
      position
    end

    # The longest prefix ids (up to boundary) shares with a conversation of
    # another key resident in a GPU slot: this GPU's slots exactly, other
    # GPUs' by their published chains (to CHAIN_BLOCK tokens).
    private def resident_opening(key, ids, boundary)
      return 0 unless @pin_limit.positive?
      best = 0
      (0...@slots).each do |s|
        next if slot_key(s) == key && key
        next unless loops(s) == loops(@live)
        tokens = slot_tokens(s)
        best = [best, SessionStore.common_prefix(tokens, ids)].max unless tokens.empty?
      end
      others = @store.members.reject { |cache| cache.equal?(self) }
      unless others.empty?
        chain = PromptCache.chain(ids)
        others.each do |cache|
          cache.residents.each do |resident|
            next if (resident.key == key && key) || (resident.loops || 1) != loops(@live)
            best = [best, PromptCache.common_chain(chain, resident.chain)].max
          end
        end
      end
      [best, boundary].min
    end

    # With pins on: when this prompt shares at least OPENING_MIN tokens with
    # another key's conversation and the cache serves less than that, its
    # prefill stops where the two part, and that opening is pinned
    # (#maybe_pin) for the next conversation that opens the same way.
    private def plan_opening(key, ids, boundary, opening, start)
      opening -= opening % @grid if @grid
      return unless @pin_limit.positive? && opening >= OPENING_MIN && opening - start >= SHARE_MIN && opening < boundary
      return if ids[0, opening].any?(&:negative?)
      @opening = opening
    end

    # With pins on and no opening planned: the longest of SMALL_OPENINGS
    # that this prompt starts with, past what the cache serves, which a
    # conversation of another key that went on differently started with
    # too (SessionStore#sighted, counted here for every such opening the
    # prompt passes). Prefill stops there and the opening is pinned, so
    # that openings shorter than SPACING, such as a stage's instructions
    # and tool list, are shared across keys as longer ones are.
    private def plan_sighted_opening(ids, boundary, start)
      return if @opening || !@pin_limit.positive?
      found = nil
      SMALL_OPENINGS.each do |n|
        next if n - start < SHARE_MIN || n >= boundary || (@grid && n % @grid != 0)
        prefix = ids[0, n]
        next if prefix.any?(&:negative?)
        found = n if @store.sighted(prefix, ids[n..].hash, @pin_limit, layout)
      end
      @opening = found
    end

    # Start this request from a pinned opening (SessionStore#pin_for). The
    # pin stays in the store for the next conversation.
    def restore_pin(pin, key, active, keep_live: false)
      same = key && key == @key
      park unless @target.tokens.empty? || (same && !keep_live)
      size = pin.tokens.size
      Profile.time('turn/pin restore') do
        @target.transfer_kv(size,pin.kv,size)
        copied_back(size)
        @target.tokens.replace(pin.tokens)
        @target.rewind(size,pin.target)
        @drafter&.rewind(pin.draft)
      end
      @store.stats.count(:pin_restores)
      # The conversation's own rollback points up to what it shared still hold.
      self.checkpoints = same ? @checkpoints.select { |n,_| n <= active } : {}
      @checkpoints[size] = [pin.target,pin.draft]
      size
    end

    # At a checkpoint every SPACING tokens: once two conversations have
    # reached this one with the same opening (SessionStore#sighted), keep the
    # opening as a pin. Prefill always stops at these positions, so a pin
    # holds exactly what prefilling the opening would.
    #
    # An opening where this prompt parts from another key's conversation
    # (#plan_opening) is pinned at once: two conversations already share it.
    # So is one that a client asked for.
    private def maybe_pin(position, ids, planned, asked: false)
      opening = position == planned
      return unless @pin_limit.positive? && ids && position.positive? && (opening || position % SPACING == 0) && ids.size > position
      return unless @target.tokens.size == position && @target.respond_to?(:kv_bytes)
      prefix = ids[0,position]
      # The rows saved must be this prompt's own.
      return unless @target.tokens == prefix
      # Image placeholders are equal for different images.
      return if prefix.any?(&:negative?)
      # The longer pin that this prompt is about to make would replace it.
      return if !opening && planned && planned > position && pin_bytes(planned) <= @store.budget/4
      # The key tells conversations apart, or without one the rest of the prompt.
      return unless opening || @store.sighted(prefix, ids[position..].hash, @pin_limit, layout, @key)
      pinned = pin_live(position, prefix, *((asked ? :asked : :parted) if opening))
      @store.stats.count(:opening_pins) if opening && pinned
    end

    private def pin_bytes(position) = @target.kv_bytes(position) + state_bytes + position*8

    # Pin prefix, the first position tokens of the live conversation, from
    # its checkpoint there. origin: see Parked. Whether the store took it.
    private def pin_live(position, prefix, origin = nil)
      bytes = pin_bytes(position)
      return false if bytes > @store.budget/4 || (origin != :asked && !@store.takes_pin?(position, @pin_limit))
      kv = []
      Profile.time('turn/pin') { @target.transfer_kv(position,kv) }
      target, draft = @checkpoints.fetch(position)
      @store.pin(Parked.new(nil,prefix,kv,target,draft,{},bytes,false,layout,nil,origin), @pin_limit, self)
    end

    # Pin the first position tokens of ids from an idle conversation in a slot
    # that starts with them, if one has a checkpoint there.
    private def pin_resident(position, ids, loops)
      opening = ids.first(position)
      slot = (0...@slots).find do |s|
        !@busy[s] && loops(s) == loops && (s == @live ? @checkpoints : @idle[s]&.checkpoints || {}).key?(position) &&
          slot_tokens(s).first(position) == opening
      end
      return unless slot && @target.respond_to?(:kv_bytes)
      activate(slot)
      @store.stats.count(:opening_pins) if !@store.pinned?(opening, layout) && pin_live(position, opening, :asked)
    end

    # keep_live: park the live conversation even if it has entry's key
    # (another branch of it).
    def resume(entry,position,keep_live: false)
      park unless entry.key && entry.key == @key && !keep_live
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      copied_back(position)
      @target.tokens.replace(entry.tokens.first(position))
      state = position == entry.tokens.size ? [entry.target,entry.draft] : entry.checkpoints.fetch(position)
      target,draft = saved_state(state)
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = {}
      @checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @checkpoints.each_value { |t,_| @spill.retain(t.first) } if @file_backed
      @store.stats.count(:restores)
    ensure
      discard(entry)
    end

    # For the request's record: so many tokens' rows, and the states there,
    # went from host memory to the GPU.
    private def copied_back(tokens)
      @copied_back = @target.kv_bytes(tokens) + state_bytes if @target.respond_to?(:kv_bytes)
    end

    def state_bytes(loops = loops(@live))
      (@loop_context ? @target.state_bytes(loops) : @target.state_bytes) + (@drafter&.state_bytes || 0)
    end
    def parked_bytes = @store.parked_bytes

    # Sizes a parked entry's bytes depend on; nil for stand-in targets.
    def layout
      # The grid keeps out entries computed with other dispatches; the
      # sizes and the last word, those of the other number of passes.
      [state_bytes, @target.kv_bytes(4096), *@grid, *("loop#{loops(@live)}" if @loop_slot == @live)] if @target.respond_to?(:kv_bytes)
    end

    def discard(entry) = @store.discard(entry, self)

    def trim_parked(count, reserved_bytes) = @store.trim(count, reserved_bytes, self)

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero? || @store.released?(@key)
      budget = @store.budget
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > budget
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= budget
      bytes += points.size*state_bytes
      shadow = take_shadow(@live)
      # A copy of the conversation the slot held before is no use.
      shadow = nil if shadow && shadow.key != @key
      @store.make_room(@key, max_entries-1, bytes, self, tokens)
      kv = @file_backed ? SpillFile.open : []
      begin
        @copied = shadow ? [shadow.tokens.size, @dirty[@live] || shadow.tokens.size].min : 0
        if shadow
          # Only the rows written since the background copy move now.
          kv = shadow.kv
          catch_up(shadow, @dirty[@live])
        else
          @target.transfer_kv(tokens.size,kv)
        end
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
      @dirty[@live] = nil
      @store.stats.parked(@key)
      # Truthy: #move_out checks that the conversation was parked.
      @store.add(Parked.new(@key,tokens.dup,kv,target,draft,points,bytes,owned,layout,@prompt_ends[@live]))
    end

    # Write every resident conversation to disk (DiskTier#save), most
    # recently used first, until the monotonic deadline; on the GPU thread
    # while the server shuts down. Leaves the slots as they are. Returns how
    # many were written.
    def persist_residents(disk, deadline)
      return 0 unless @target && !@file_backed
      written = 0
      (0...@slots).sort_by { |s| -@used[s] }.each do |s|
        break if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        next if @busy[s] || slot_tokens(s).empty? || @store.released?(slot_key(s))
        activate(s)
        tokens = @target.tokens
        points = @checkpoints.dup
        tip = points.delete(tokens.size)
        kv = []
        @target.transfer_kv(tokens.size, kv)
        target, draft = tip || snapshot
        points[tokens.size] = tip if tip
        bytes = @target.kv_bytes(tokens.size) + (points.size+1)*state_bytes + tokens.size*8
        written += 1 if disk.save(Parked.new(@key, tokens.dup, kv, target, draft, points, bytes, true, layout, @prompt_ends[s]))
      end
      written
    end

    # Copy part of an idle resident conversation's KV rows to the store, on
    # the GPU thread while no request runs (SlotScheduler's idle work): at
    # most SYNC_TOKENS tokens. True if it did anything, false once every
    # long enough slot is current or out of room.
    #
    # The recurrent state (about 60 MB whatever the length) is left to the
    # park itself: copying it here would only pay off if nothing ran on the
    # slot in between, and it costs host memory and allocation churn after
    # every request. The rows are what grows with the conversation.
    def sync_step
      return false unless @sync && @target && @target.respond_to?(:append_kv)
      slot = ([@live] + (0...@slots).to_a).uniq.find { |s| needs_sync?(s) }
      return false unless slot
      @busy[slot] = true
      graphs = @lifetime
      activate(slot)
      Profile.time('sync') { sync_live(slot) }
      true
    rescue StandardError
      # A failed transfer may have left the device in any state.
      lose_graph
      raise
    ensure
      @busy[slot] = false if slot && graphs && @lifetime.equal?(graphs)
    end

    # Whether slot's conversation has all its KV rows copied to the store.
    def synced?(slot)
      shadow = shadow(slot)
      !!(shadow && @dirty[slot].nil? && shadow.key == slot_key(slot) && shadow.tokens.size == slot_tokens(slot).size)
    end

    private def needs_sync?(s)
      !@busy[s] && !@full[s] && slot_tokens(s).size >= SYNC_MIN_TOKENS && !synced?(s) && !@store.released?(slot_key(s))
    end

    private def shadow(slot)
      shadow = @shadows[slot]
      shadow if shadow && @store.shadow?(shadow)
    end

    private def mark_dirty(slot, position)
      @dirty[slot] = [@dirty[slot] || position, position].min
      @full[slot] = false
    end

    # Out of the store for good, for this cache to park; nil if it was dropped.
    private def take_shadow(slot)
      shadow = @shadows[slot]
      @shadows[slot] = nil
      shadow if shadow && @store.take_shadow(shadow)
    end

    # Bring shadow's rows up to the live tokens (rows from dirty on were
    # rewritten).
    private def catch_up(shadow, dirty)
      tokens = @target.tokens
      keep = [shadow.tokens.size, dirty || shadow.tokens.size].min
      @target.truncate_kv(shadow.kv, keep) if keep < shadow.tokens.size
      @target.append_kv(keep, tokens.size, shadow.kv) if keep < tokens.size
      shadow.tokens = tokens.dup
    end

    private def sync_live(slot)
      tokens = @target.tokens
      shadow = shadow(slot)
      if shadow && shadow.key != @key
        @store.drop_shadow(shadow, self)
        shadow = nil
      end
      unless shadow
        shadow = @shadows[slot] = Shadow.new(@key, [], [], 0)
        @store.add_shadow(shadow, self)
        @dirty[slot] = nil
      end
      dirty = @dirty[slot]
      if dirty
        keep = [shadow.tokens.size, dirty].min
        @target.truncate_kv(shadow.kv, keep)
        shadow.tokens = shadow.tokens.first(keep)
        shadow.bytes = @target.kv_bytes(keep) + keep*8
        @dirty[slot] = nil
      end
      from = shadow.tokens.size
      return if from >= tokens.size
      upto = [from + SYNC_TOKENS, tokens.size].min
      extra = @target.kv_bytes(upto) - @target.kv_bytes(from) + (upto-from)*8
      return @full[slot] = true unless @store.grow_shadow(shadow, extra)
      @target.append_kv(from, upto, shadow.kv)
      shadow.tokens.concat(tokens[from...upto])
    end
    public :sync_step, :synced?, :persist_residents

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

    # opening: a position to pin at (#maybe_pin), asked: by a client.
    def checkpoint(position, ids = nil, opening = nil, asked: false)
      kept = @checkpoints.select { |n,_| n % SPACING == 0 || n >= position - FINE_WINDOW }
      bytes = state_bytes
      budget = @store.budget
      if bytes > budget
        self.checkpoints = kept
        return
      end
      # Room for this conversation's checkpoints with what is parked in place,
      # and without: thinned out, they are worth more than the oldest parked
      # conversations, which #trim_parked then drops. Pins stay.
      held = idle_checkpoint_bytes + @store.checkpoint_bytes(except: self) + @store.pin_bytes
      full = ->(parked) { kept.size >= MAX_CHECKPOINTS || (kept.size+1)*bytes + held + parked > budget }
      if full.call(parked_bytes)
        sparse = PromptCache.thin_checkpoints(kept.keys.select { |n| n % SPACING == 0 }, position)
        kept = kept.select { |n,_| sparse.include?(n) || n >= position - FINE_WINDOW }
      end
      kept.shift while !kept.empty? && full.call(0)
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
      maybe_pin(position, ids, opening, asked: asked)
    end
  end
end
