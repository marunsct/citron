require 'tmpdir'
require_relative 'generation'
require_relative 'cache_stats'
require_relative 'profile'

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
    MAX_CHECKPOINTS = 32
    # A checkpoint at the end of a prompt costs about as much as prefilling
    # a few dozen tokens (it reads every recurrent state back to the host).
    # Closer than this to the previous one, rolling back recomputes less.
    MIN_TAIL = 64
    # owned: the target state belongs to this entry alone (no checkpoint
    # shares it), so its strings can be reused once the entry goes.
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :owned)
    # Spare sets of recurrent-state strings kept for the next snapshot.
    # Filling fresh 60 MB allocations costs several times the copy itself.
    STATE_POOL = 2
    Idle = Struct.new(:key, :checkpoints, :draft)
    # CITRON_SLOT_TRACE=1 logs the cost of every slot switch.
    TRACE = ENV['CITRON_SLOT_TRACE'] == '1'
    attr_reader :cached_tokens, :slots
    # How the last request's prompt was served (CacheStats::Outcome).
    attr_reader :outcome
    # Counters for every request this cache served (CacheStats).
    attr_reader :stats

    # batched: decoding requests in different slots share one step of the
    # GPU (Qwen4Verifier#step_batch) when they run under a SlotScheduler.
    # With a drafter, a request runs DFlash2 rounds while fewer than
    # draft_batch_min requests are decoding, and otherwise joins the batched
    # steps (one token per row), switching back once the others finish.
    # Langfix requests batch too: each row carries its own language phase.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192,
                   storage: :ram, images: nil, slots: 1, batched: true, draft_batch_min: 2, draft_batch_adapt: false)
      raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
      raise ArgumentError, 'parallel slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?
      raise ArgumentError, 'draft-batch-min must be at least 2' unless draft_batch_min.is_a?(Integer) && draft_batch_min >= 2
      @slots = slots
      @draft_batch_min = draft_batch_min
      @draft_batch_adapt = draft_batch_adapt
      @batched = batched && slots > 1 && !ENV.key?('CITRON_SPLIT_FFN')
      @pending = []
      @state_pool = []
      reset_slots
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      @file_backed = storage == :file
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @stats = CacheStats.new
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      # Not evictions: nothing is counted.
      discard(@parked.shift) until @parked.empty?
      release_graph
      @spill&.close
    end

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
      @region = (0...@slots).to_a
      @idle = Array.new(@slots)
      @busy = Array.new(@slots, false)
      @decoding = Array.new(@slots, false)
      @windows = Array.new(@slots)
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
    end

    def busy_slots = @busy.count(true)

    # Prefer the slot that holds this conversation, then the longest shared
    # prefix, then an empty slot, then the least recently used one.
    private def acquire(key, ids, reuse)
      free = (0...@slots).reject { |s| @busy[s] }
      raise 'no free slot' if free.empty?
      slot = free.find { |s| key && slot_key(s) == key }
      if !slot && reuse && !key
        best = free.filter_map do |s|
          next unless slot_key(s).nil?
          tokens = slot_tokens(s)
          n = 0
          n += 1 while n < tokens.size && n < ids.size && tokens[n] == ids[n]
          [n,s] if n.positive?
        end.max
        slot = best&.last
      end
      slot ||= free.find { |s| slot_tokens(s).empty? }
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
      @idle.sum { |entry| entry ? entry.checkpoints.size : 0 } * state_bytes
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
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, pause: nil, quantum: 32, header: nil, &emit)
      stats = @stats
      busy_key = stats.begin_key(key)
      sampling = sampling.for_generation(@vocab, ids)
      bind(ids.size-1)
      graphs = @lifetime
      slot = acquire(key,ids,reuse)
      Profile.time('turn/activate') { activate(slot) }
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
      position = Profile.time('turn/select session') { select_session(key,ids,boundary,reuse,busy:busy_key,header:header) }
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
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        Profile.time('turn/prefill') do
          @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
            timings&.advance_prompt(n)
            next unless @drafter
            offset = [stop-2048-first,0].max
            retained = [n-2048,0].max
            (offset...n).step(32) do |i|
              @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
            end
          end
        end
        if limit.zero? || stop % SPACING == 0 || stop - (@checkpoints.keys.max || 0) >= MIN_TAIL
          Profile.time('turn/checkpoint') { checkpoint(stop) }
        end
        yield_gpu.call if @target.position < boundary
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
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        draft_decode(slot,token,limit,sampling,rng,seed,graphs,pause,emit_token,emit,timings)
      elsif @batched && pause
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
    rescue Cancelled, Stale
      # Both happen only at a pause, where the device state is whole (or
      # already belongs to newer graphs).
      raise
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    ensure
      if slot && @lifetime.equal?(graphs)
        @busy[slot] = false
        @decoding[slot] = false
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
    def draft_decode(slot, token, limit, sampling, rng, seed, graphs, pause, emit_solo, emit, timings = nil)
      @decoding[slot] = true
      draft_rng = Random.new(seed ^ 0x85ebca6b)
      # Sampled requests may only stop on what precedes each proposal.
      adaptive = @windows[slot] = DFlash2::AdaptiveWindow.new(causal: !sampling.greedy_throughout?)
      stop = @batched && pause ? -> { crowded? } : nil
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
            DFlash2.decode(@target,@drafter,@vocab,anchor,limit-emitted,@capacity,8,sampling,rng,draft_rng,0.35,adaptive,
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
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      key = [batch]
      return if key == @configuration
      park_all if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model,slots:@slots) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:Sampling::MAX_TOP_K,penalties:true,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens,slots:@slots,batched:@batched) do |target|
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
      return [n,n] if n == tokens.size
      [n, checkpoints.keys.select { |pos| pos <= n }.max || 0]
    end

    def select_session(key, ids, boundary, reuse, busy: false, header: nil)
      live = @target.tokens
      same = reuse && key == @key
      common, active = same ? match(live,@checkpoints,ids,boundary) : [0,0]
      # The history this request continues, as [its size, the prefix it
      # shares with the prompt]; only to explain the outcome.
      history = [live.size, common] if same && !live.empty? && (key || common.positive?)
      shared = {}.compare_by_identity
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          c, n = match(entry.tokens,entry.checkpoints,ids,boundary)
          shared[entry] = [entry.tokens.size, c]
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        history = shared[best]
      elsif key && !history
        history = shared.values.max_by(&:last)
      end
      @outcome = explain(reuse, key, history, position, best ? 'parked' : position.positive? ? 'live' : 'none', busy, header)
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        resume(best,position)
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        self.checkpoints = {}
      end
      position
    end

    # Why the prompt was or was not served whole (CacheStats::REASONS).
    def explain(reuse, key, history, position, path, busy, header)
      previous = @stats.swap_header(key, header)
      return CacheStats::Outcome.new('none', 'cache_prompt_false', nil, nil, 0, nil) unless reuse
      if history
        size, common = history
        return CacheStats::Outcome.new(path, 'hit', nil, nil, 0, nil) if common == size
        reason = previous && previous != header ? 'tools_or_effort_changed' : 'diverged'
        return CacheStats::Outcome.new(path, reason, common, position, [common-position,0].max, key && size-common)
      end
      reason = if busy then 'key_busy'
               elsif !key then 'no_key'
               elsif @stats.take_evicted(key) then 'evicted'
               else 'key_not_found'
               end
      CacheStats::Outcome.new(path, reason, nil, nil, 0, nil)
    end

    def resume(entry,position)
      park unless entry.key && entry.key == @key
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

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def discard(entry)
      recycle(entry.target.first) if entry.owned && entry.target.is_a?(Array)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    def trim_parked(count, reserved_bytes)
      while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
        cause = @parked.size > count ? 'count' : 'bytes'
        entry = @parked.shift
        discard(entry)
        @stats.evicted(cause, entry.key)
      end
    end

    # What the cache holds in host memory now, for metrics; read from
    # other threads, so only approximate while a request runs. There are
    # no background copies or pins on this branch.
    def occupancy
      parked = @parked.dup
      checkpoints = @target ? (@checkpoints.size + @idle.sum { |entry| entry ? entry.checkpoints.size : 0 }) * state_bytes : 0
      {parked_bytes: parked.sum(&:bytes), parked_entries: parked.size, shadow_bytes: 0, shadow_entries: 0, pin_bytes: 0, pin_entries: 0,
       checkpoint_bytes: checkpoints, budget_bytes: @budget, limit_bytes: @budget}
    end
    public :occupancy

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      if @key && (old = @parked.find { |entry| entry.key == @key })
        @parked.delete(old)
        discard(old)
        @stats.evicted('replaced')
      end
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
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
      @parked << Parked.new(@key,tokens.dup,kv,target,draft,points,bytes,owned)
    end

    def checkpoint(position)
      kept = @checkpoints.select { |n,_| n % SPACING == 0 }
      bytes = state_bytes
      if bytes > @budget
        self.checkpoints = kept
        return
      end
      kept.shift while !kept.empty? && (kept.size >= MAX_CHECKPOINTS || (kept.size+1)*bytes + parked_bytes + idle_checkpoint_bytes > @budget)
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
    end
  end
end
