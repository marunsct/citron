require_relative 'qwen4_prompt_graph'
require_relative 'slot_rows'
require_relative 'profile'

module Citron
  # All widths share a single set of weights, KV caches and recurrent state.
  class Qwen4VerifierGraph < Qwen4PromptGraph
    WIDTH_MODES = {1=>0, 2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    SAVE = 5
    RESTORE = 6
    # Commit of 1 to 8 accepted verification rows.
    COMMIT_MODES = {1=>7, 2=>8, 3=>9, 4=>10, 5=>11, 6=>12, 7=>13, 8=>24}.freeze
    PROMPT_FEATURES = 15
    TAIL_WIDTH = 32
    # Batch speculation: verification rows of several resident sequences in
    # one schedule, [sequences, rows each] => mode. Each sequence's rows are
    # one segment, at consecutive positions in its own slot region.
    SEGMENT_MODES = {[2,4]=>40, [3,2]=>41, [4,2]=>42}.freeze
    # Commit of every segment's accepted rows (#write_segment_commit).
    SEGMENT_COMMIT = 43
    SEGMENTS_MAX = 4
    # Fused row kernels that take each segment's slot from the slot table.
    SEGMENT_KERNELS = %w[qwen4_delta_input_segments qwen4_verify_delta_segments qwen4_sparse_tiles_rows
                         qwen4_select0_rows qwen4_select1_rows qwen4_select2_rows qwen4_select3_rows].freeze
    STATE_OPERANDS = {1=>3,28=>5,29=>2}.freeze
    attr_reader :raw_logits, :vocab_size, :tap

    def initialize(*args, taps: [], device_features: false, **kwargs)
      @prefix_states = {}
      @segment_rows = nil
      @recurrent_commits = []
      @device_features = device_features
      @tap_layers = taps
      super(*args, **kwargs)
      @copies = @zero.map { |src,words| [src,reserve(words),words] }
      if @segment_rows
        # Small states with per-row snapshots, for SEGMENT_COMMIT.
        entries = @copies.filter_map { |live,_,words| (saved = @prefix_states[live]) && [live,saved,words] }
        unless entries.empty?
          @segment_copy_words = entries.flatten.pack('L*')
          @segment_copies = reserve(entries.size*3)
        end
      end
    end

    # One ideal read per active tensor element. The GGUF row size includes
    # scale and quantization metadata. Only selected expert slices contribute.
    def active_weight_bytes(gguf: false)
      @weights.values.sum do |_,t,expand|
        rows = t.dims.drop(1).reduce(1,:*)
        if t.name.end_with?('_exps.weight')
          rows = rows / t.dims.last * meta('expert_used_count')
        end
        rows * (gguf ? Weights.row_size(t) : weight_row_bytes(t, expand))
      end
    end

    def head_weight
      @weights.fetch('output.weight').first
    end

    def verification_times(ctx, width)
      prompt_times(ctx,*@verify.fetch(width))
    end

    # Params of the 2-8 row verification schedules, by width, with row r
    # moved to slot region regions[r]. All zeros give the recorded params.
    def relocated_verify_params(regions)
      widths = verify_widths
      schedules = widths.map { |w| @verify.fetch(w) }
      widths.zip(SlotRows.new(@slot_buffers).relocate(schedules,regions,generic_row_kernel)).to_h
    end

    # Fused row kernels that still address slot 0 of a per-sequence buffer
    # whatever the rows' regions. Batched decode needs slot-aware versions.
    def slot_bound_row_kernels
      schedules = verify_widths.map { |w| @verify.fetch(w) }
      SlotRows.new(@slot_buffers).slot_bound(schedules,generic_row_kernel).map do |kernel|
        @prompt_kernels.key(kernel)&.first || kernel
      end
    end

    # Layouts of #write_segment_rows, empty unless opened with batched: true
    # and every fused row kernel of their schedules is slot-aware.
    def segment_layouts = @segment_rows ? @segment_rows.keys : []

    # Point the rows of a segment schedule at their sequences' regions:
    # segment s (rows s*width...(s+1)*width) is in region regions[s].
    def write_segment_rows(arena, layout, regions)
      schedule = @segment_rows.fetch(layout)
      count, width = layout
      raise ArgumentError, 'one region per segment' unless regions.size == count
      rows = regions.flat_map { |r| [r]*width }
      params, = SlotRows.new(@slot_buffers).relocate([schedule],rows,generic_row_kernel)
      arena[schedule[0]*4,params.bytesize] = params
      arena[slot_table*4,rows.size*4] = rows.pack('L*')
    end

    # Segment table for SEGMENT_COMMIT: per segment its region, first row
    # and accepted rows ([region, first, count], at most SEGMENTS_MAX).
    def write_segment_commit(arena, segments)
      raise ArgumentError, 'too many segments' if segments.size > SEGMENTS_MAX
      words = segments.flatten + [0]*(3*(SEGMENTS_MAX-segments.size))
      arena[@segment_table*4,words.size*4] = words.pack('L*')
    end

    private

    def verify_widths = @verify.keys.select { |w| w.between?(2,8) }.sort

    # Verification schedules for several sequences at once (batch
    # speculation): like the 2-8 row verification widths, but each segment
    # of `width` rows belongs to its own sequence. Generic per-row records
    # move to their segment's region (SlotRows); the fused DeltaNet input
    # and update, sparse attention and pool selection read the slot table.
    # Records are not shared with other widths, so relocation moves only them.
    def build_segment_schedules
      return unless @batch_rows_enabled
      slot_table
      @segment_table = reserve(3*SEGMENTS_MAX)
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      prefixes, @param_prefixes = @param_prefixes, nil
      @segment_rows = {}
      @saving_prefix = true
      begin
        SEGMENT_MODES.each_key do |count,width|
          next if count*width > full.first
          @batch = count*width
          @segments = width
          @expert_order = nil
          yield
          mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
          @segment_rows[[count,width]] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
      ensure
        @saving_prefix = false
        @segments = nil
        @param_prefixes = prefixes
        @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
      end
      # Without a slot-aware version of every fused kernel that names a slot
      # buffer, a segment would read another sequence's state: no layouts.
      unaware = SlotRows.new(@slot_buffers).slot_bound(@segment_rows.values,generic_row_kernel).map do |kernel|
        @prompt_kernels.key(kernel)&.first || kernel
      end - SEGMENT_KERNELS
      unless unaware.empty?
        warn "citron: batch speculation off, kernels without slot rows: #{unaware.join(', ')}" if ENV['CITRON_DEBUG']
        @segment_rows = nil
        return
      end
      @segment_copy_kernel = prompt_kernel('qwen4_segment_copy')
      @segment_commit_kernel = prompt_kernel('qwen4_delta_commit_segments') unless @recurrent_commits.empty?
    end

    # DFlash2 consumes each tapped attention block's normalized, gated input.
    def mix(x, prefix, **kwargs)
      result = super
      if prefix == 'hc_attn' && @tap_layers.include?(@layer)
        raise 'multiple feature taps in one group' if @tap
        @tap = result.first
      end
      result
    end

    # Small states keep a snapshot after each verification row.
    def state(words, rows: true)
      live = super(words)
      return live unless rows
      # Batched decode will give each row's sequence its own snapshots.
      saved = slot_reserve(8*words, transient: true)
      @prefix_states[live] = saved
      @strides[saved] = words
      live
    end

    def recurrent_state(words) = state(words, rows: false)
    def recurrent_inputs(words) = reserve(words)

    def recurrent_commit(inputs, coefficients, state, kh, vh)
      @recurrent_commits << [inputs, coefficients, state, kh, vh]
    end

    def prompt_op(kernel,groups,args,first,count)
      if @saving_prefix && kernel.zero? && (operand=STATE_OPERANDS[args.first])
        args = args.dup
        args[13] = @prefix_states.fetch(args[operand])
        args[14] = @batch
      end
      super
    end

    def prefix_state(state) = @prefix_states.fetch(state)

    def token_fields(op)
      @saving_prefix && STATE_OPERANDS.key?(op) ? super+[13] : super
    end

    def compact_tap? = @shared_scratch && @device_features && @batch > 2048 && @tap
    def pinned_temporaries = compact_tap? ? super : super + [@tap].compact

    def pack_temporaries(spans,base,others = [])
      spans.fetch(@tap)[1] = @dispatches.size if compact_tap?
      super
    end

    def relocate_extra_inputs(resolve)
      super
      if @tap
        @tap = resolve.call(@tap)
        if compact_tap?
          @tap_source = @tap
          @tap = reserve(@emb*2048)
        end
      end
    end

    def relocate_extra_schedules(resolve)
      super
      [*@verify.values,*@segment_rows&.values].each do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def extra_transfer_ranges
      ranges = super
      @segment_rows&.each_value { |base,params,_| ranges << [base,params.bytesize/4] }
      ranges << [@segment_table,3*SEGMENTS_MAX] if @segment_rows
      ranges << [@segment_copies,@segment_copy_words.bytesize/4] if @segment_copies
      ranges << [@tap,@emb*@batch] if @tap && !@device_features
      ranges << [@raw_logits,@vocab_size] if @raw_logits
      ranges
    end

    def record_aux_outputs(ctx,width)
      super
      if @tap_source
        rows = [width,2048].min
        Compute.link(ctx,ctx,@tap*4,(@tap_source+(width-rows)*@emb)*4,rows*@emb*4)
      end
      return unless @tap && !@device_features
      # Full-batch features stay in their pinned device ranges until requested.
      return if width == @batch && width > TAIL_WIDTH
      Compute.output(ctx,@tap*4,width*@emb*4)
    end

    def select_output(greedy)
      @raw_logits, @vocab_size = @output, @output_size
      super
    end

    def build_prompt_schedule
      max_batch = @batch
      raise 'verifier needs storage for at least eight rows' if max_batch < 8
      super
      main = [@prompt_base,@prompt_params,@prompt_dispatches]
      @verify = {}
      @saving_prefix = true
      @param_prefixes = {}
      WIDTH_MODES.keys.reverse_each do |width|
        next if width == 1
        @batch = width
        @expert_order = nil
        # Every width, the head's eight included, records verification rows:
        # its ordinary 8-row schedule is a short prefill tail, whose fused
        # norm and projections need not round like decode.
        super
        mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
        @verify[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @param_prefixes = nil
      # Kernel ids are final once the layers have registered their weights.
      @commit_kernel = prompt_kernel('qwen4_delta_commit') unless @recurrent_commits.empty?
      @saving_prefix = false
      @batch = max_batch
      @prompt_base,@prompt_params,@prompt_dispatches = main
      build_tail_schedules { super }
      build_batch_schedules { super }
      build_segment_schedules { super }
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base,data,_| arena[base*4,data.bytesize] = data }
      @segment_rows&.each_value { |base,params,_| arena[base*4,params.bytesize] = params }
      if @segment_copies
        arena[@segment_copies*4,@segment_copy_words.bytesize] = @segment_copy_words
        write_segment_commit(arena,[])
      end
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @segment_rows&.each do |layout,(base,params,dispatches)|
        rows = layout.reduce(:*)
        Compute.check(Compute.begin_extra(ctx,SEGMENT_MODES.fetch(layout)-2))
        Compute.inputs(ctx,[[slot_table*4,rows*4],[base*4,params.bytesize]])
        record_prompt_rows(ctx,previous,rows,dispatches)
        record_aux_outputs(ctx,rows)
        Compute.output(ctx,@output*4,rows*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      if @segment_rows
        Compute.check(Compute.begin_extra(ctx,SEGMENT_COMMIT-2))
        Compute.inputs(ctx,[[@segment_table*4,3*SEGMENTS_MAX*4]])
        last = @recurrent_commits.empty?
        if @segment_copies
          copies = @segment_copy_kernel
          params = [@segment_copies,@segment_table].fill(0,2...16).pack('L16')
          record_grid(ctx,copies,params,@segment_copy_words.bytesize/12,SEGMENTS_MAX,!last)
        end
        unless last
          commit = @segment_commit_kernel
          @recurrent_commits.each_with_index do |(inputs,coefficients,state,kh,vh),i|
            params = [inputs,coefficients,state,0,kh,vh,0,0,@segment_table,slot_stride(state)].fill(0,10...16).pack('L16')
            record_grid(ctx,commit,params,128*vh/2,SEGMENTS_MAX,i+1 < @recurrent_commits.size)
          end
        end
        Compute.check(Compute.finish(ctx))
      end
      @verify.each do |width,(_,_,dispatches)|
        mode = WIDTH_MODES.fetch(width)
        if (replay = ENV['CITRON_REPLAY'])
          # Timing diagnostic: run one category of dispatches twice. Generic
          # per-token ops are named by opcode, e.g. op29.
          names = replay.split(',')
          kernels = @prompt_kernels.invert
          dispatches = dispatches.flat_map do |d|
            name = kernels[d[0]]&.first.to_s
            if name.start_with?('decode_qwen4_prompt')
              # Verification widths may share another width's parameter rows.
              word = d[1].unpack1('L')*16
              b,ps, = @verify.values.find { |b,ps,_| word >= b && word < b+ps.bytesize/4 }
              name = "op#{ps.byteslice((word-b)*4,4).unpack1('L')}" if b
            end
            names.any? { |n| name == n || (n.end_with?('*') && name.start_with?(n.chomp('*'))) } ? [d,d] : [d]
          end
        end
        Compute.check(Compute.begin_extra(ctx, mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      if @batch > TAIL_WIDTH && !@device_features
        Compute.check(Compute.begin_extra(ctx,PROMPT_FEATURES-2))
        Compute.output(ctx,@tap*4,@batch*@emb*4) if @tap
        Compute.check(Compute.finish(ctx))
      end
      [[SAVE,nil],[RESTORE,nil],*COMMIT_MODES.map(&:reverse)].each do |mode,rows|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        regions = @copies.filter_map do |live,saved,words|
          if mode == SAVE
            [live,saved,words]
          elsif mode == RESTORE
            [saved,live,words]
          elsif (snapshots = @prefix_states[live])
            [snapshots+(rows-1)*words,live,words]
          end
        end
        Compute.local_copies(ctx,regions.flatten.map { |v| v*4 }.pack('Q*'),regions.size) unless regions.empty?
        if rows
          # Apply the accepted rows to each DeltaNet state. The layers are
          # independent; the last dispatch's barrier covers them all.
          @recurrent_commits.each_with_index do |(inputs,coefficients,state,kh,vh),i|
            params = [inputs,coefficients,state,0,kh,vh,rows,0].fill(0,8...16).pack('L16')
            record_grid(ctx,@commit_kernel,params,128*vh/2,1,i+1 < @recurrent_commits.size)
          end
        end
        # Only the explicit logits audit submits SAVE on the output head.
        Compute.output(ctx,@raw_logits*4,@vocab_size*4) if @raw_logits && mode == SAVE
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  class Qwen4Verifier
    attr_reader :position, :device

    # The groups that #open records, laid out without a device: Plan reads
    # the memory they take from them before a model is loaded. cached:
    # whether they serve one prompt after another (#open with a lifetime).
    def self.layout(model, capacity, langfix: false, candidates: 20, penalties: false, taps: [], batch: 32, device_features: false, prompt_tokens: nil, split_ffn: ENV.key?('CITRON_SPLIT_FFN'), ordinary: false, looped: nil, loop_context: nil, cached: false, slots: 1, batched: false)
      raise ArgumentError, 'invalid context' unless capacity.between?(1,model.metadata.fetch('qwen4exp.context_length'))
      raise ArgumentError, 'invalid candidate count' unless candidates.between?(1,64)
      layers = model.metadata.fetch('qwen4exp.block_count')-model.metadata.fetch('qwen4exp.nextn_predict_layers')
      # Batched decode across slots (#step_batch) records 2-8 row schedules
      # in every group, including an eight-row head for ordinary decoding.
      raise ArgumentError, 'batched decode needs several slots' if batched && slots < 2
      raise ArgumentError, 'batched decode needs a prefill batch of at least 8' if batched && batch < 8
      raise ArgumentError, 'batched decode uses the fused row kernels (unset CITRON_SPLIT_FFN)' if batched && split_ffn
      options = {split_ffn: split_ffn, prompt_tokens: prompt_tokens, cached: cached, prompt_cache_layer: layers-1, slots: slots}
      options[:batch_rows] = true if batched
      if loop_context
        raise ArgumentError, 'invalid loop context' unless loop_context.is_a?(Integer) && loop_context.positive?
        raise ArgumentError, 'looping on request needs graphs that outlive a prompt' unless cached
        options[:loop_context] = [loop_context,capacity].min
      end
      head = {logits:true,langfix:langfix,candidates:candidates,penalties:penalties}
      if ordinary
        groups = Qwen4CompletionGraph.groups(model,0...layers,capacity,batch,looped:looped,**options)
        groups << (batched ? Qwen4VerifierGraph.new(model,[],capacity,batch:8,batch_rows:true,**head) : Qwen4.new(model,[],capacity,**head))
      else
        groups = Qwen4VerifierGraph.groups(model,0...layers,capacity,batch,taps:taps,looped:looped,device_features:device_features,**options)
        groups << Qwen4VerifierGraph.new(model,[],capacity,batch:8,batch_rows:batched,**head)
      end
    end

    # With penalties the graph always applies the penalty step, and each
    # request sets its strengths through #sampling= (neutral by default).
    # loop_context: with looped, each sequence runs one pass or three
    # (#loops=), one of them at a time three, up to loop_context tokens.
    # The other options are those of #layout.
    def self.open(model, capacity, gpu_index: nil, candidates: 20, sampling: nil, penalties: sampling&.penalties?, batch: 32, loop_context: nil, lifetime: nil, **options, &work)
      groups = layout(model,capacity,candidates:candidates,penalties:penalties,batch:batch,loop_context:loop_context,cached:!!lifetime,**options)
      loop_context &&= [loop_context,capacity].min
      embedding = Qwen4Embedding.new(model)
      lifetime&.defer { embedding.close }
      bind = lambda do |active,device|
        if active.size == groups.size
          work.call(new(active,embedding,capacity,candidates,device,batch,sampling,track: !!lifetime,penalties: penalties,loop_context: loop_context))
        else
          g = groups.fetch(active.size)
          prev = g.source ? [g.source.ctx,g.source.output] : [active.last[1],active.last[0].output] unless active.empty?
          g.run(resident:true,previous:prev,gpu_index:gpu_index,readback:g==groups.last,lifetime:lifetime) do |ctx,arena,name|
            bind.call(active+[[g,ctx,arena]],name)
          end
        end
      end
      bind.call([],nil)
    ensure
      embedding&.close unless lifetime
    end

    def initialize(active, embedding, capacity, candidates, device, batch, sampling=nil, track: false, penalties: sampling&.penalties?, loop_context: nil)
      @embedding, @candidates, @device, @batch = embedding, candidates, device, batch
      # The groups that work on several sequences at once are those of one pass.
      @main = View.of(active.reject { |g,_,_| loop_context && g.pass.positive? },capacity,1)
      @looped = View.of(active,loop_context,LOOPS) if loop_context
      use(@main)
      @tokens = [] if track
      @initial_history = embedding.checkpoint if track
      @position = 0
      @rope = RotaryPositions.new
      @penalty_history = [] if penalties
      @fresh_history = embedding.checkpoint
      self.sampling = sampling
    end

    attr_reader :candidates

    # The groups that a sequence runs through, and what depends on them.
    # An adapter that loops on request gives two: all of them, and those
    # without the second and third pass.
    View = Struct.new(:active, :chain, :capacity, :loops, :zero_ranges) do
      def self.of(active, capacity, loops) = new(active, active.map { |_,ctx,_| ctx }, capacity, loops)
    end
    # Passes through the looped layers with the adapter.
    LOOPS = 3

    # Passes that the live sequence runs, 1 or LOOPS.
    def loops = @view.loops

    # Set for a sequence before its first token, after #rewind(0): the
    # states of the two kinds differ. Passes two and three hold the state of
    # one sequence whatever its slot, so at most one slot may loop.
    def loops=(loops)
      return if loops == @view.loops
      raise 'pending verification' if @pending || @pending_segments
      raise ArgumentError, "cannot run #{loops} passes" unless loops == 1 || (@looped && loops == LOOPS)
      flush_deferred
      use(loops == 1 ? @main : @looped)
    end

    private def use(view)
      @view, @active, @chain, @capacity = view, view.active, view.chain, view.capacity
    end

    # The penalty strengths that the next rows apply. Settings without
    # penalties write neutral values (no presence, repetition 1).
    def sampling=(sampling)
      @penalty_settings = sampling ? [sampling.presence_penalty, sampling.repetition_penalty] : [0.0, 1.0]
    end

    attr_reader :tokens, :images
    # The committed tokens that the penalty step looks at (nil without penalties).
    attr_reader :penalty_history
    attr_writer :langfix_phase

    # The encoder whose image tokens prompts may contain.
    def images=(images)
      @images = images
      @rope = RotaryPositions.new(images)
      @rope.sync(@tokens.first(@position)) if @tokens
    end

    # loops: for sequences with that many passes (default: the live one).
    def state_bytes(loops = @view.loops) = (loops == 1 ? @main : @looped).active.sum { |g,_,_| g.zero.sum { |_,words| words*4 } }
    def kv_bytes(tokens) = @active.sum { |g,_,_| g.kv_bytes(tokens) }

    def transfer_kv(tokens, kv, stored_tokens = nil)
      pos = 0
      Profile.time('state/kv transfer') { @active.each { |g,ctx,_| pos = g.transfer_kv(ctx,tokens,kv,stored_tokens,pos) } }
    end

    # Copy the KV rows of tokens from...to into kv (see Graph#append_kv).
    def append_kv(from, to, kv)
      pos = 0
      Profile.time('state/kv transfer') { @active.each { |g,ctx,_| pos = g.append_kv(ctx,from,to,kv,pos) } }
    end

    def truncate_kv(kv, tokens)
      pos = 0
      @active.each { |g,_,_| pos = g.truncate_kv(tokens,kv,pos) }
    end

    # into: the states of an earlier snapshot that nothing uses any more;
    # their strings are filled again instead of allocating new ones.
    def snapshot(into: nil)
      flush_deferred
      Profile.time('state/save gpu') { Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::SAVE_STATE)) }
      states = Profile.time('state/read host') do
        first = 0
        @active[0...-1].flat_map do |g,_,arena|
          reuse = into&.[](first,g.zero.size)
          first += g.zero.size
          Compute.read_state(arena,g.zero,reuse)
        end
      end
      [states,@embedding.checkpoint]
    end

    def rewind(position, snapshot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      # A deferred segment commit also keeps other regions' tokens.
      flush_deferred if @deferred_restore == Qwen4VerifierGraph::SEGMENT_COMMIT
      states, history = snapshot
      if states
        reader = states.each
        Profile.time('state/write host') do
          @active[0...-1].each do |g,_,arena|
            Compute.write_state(arena,g.zero,Array.new(g.zero.size) { reader.next })
          end
        end
        Profile.time('state/load gpu') { Compute.check(Compute.run_chain(@chain,@active.size-1,Compute::LOAD_STATE)) }
      else
        # A new sequence: fill the live state with zeros on the device.
        Profile.time('state/zero gpu') do
          @view.zero_ranges ||= @active[0...-1].map { |g,_,_| Compute.pack_ranges(g.zero) }
          @active[0...-1].each_with_index do |(g,ctx,_),i|
            Compute.zero_regions(ctx,@view.zero_ranges[i],g.zero.size) unless g.zero.empty?
          end
        end
      end
      @tokens.slice!(position..)
      @position = position
      # Restoring a parked session replaces the history, which may be longer.
      @rope.sync(@tokens)
      @embedding.restore(history || @initial_history)
      @penalty_history = Images.plain(@tokens.last(Sampling::HISTORY)) if @penalty_history
      @pending = @deferred_restore = nil
    end

    # Host-side half of a resident sequence; its device half sits in one
    # slot-major region of every group.
    SlotContext = Struct.new(:tokens, :position, :rope, :history, :penalty_history, :langfix_phase, :loops)

    def slots = @active.first.first.slots

    # Exchange the live sequence (region 0, which the recorded commands
    # address) with the sequence held in region `other`. The device copy
    # stays in VRAM; host bookkeeping swaps with it.
    def swap_slot(other)
      return if other.zero?
      raise 'pending verification' if @pending
      raise ArgumentError, "invalid slot #{other}" unless other.between?(1,slots-1)
      flush_deferred
      @slot_contexts ||= Array.new(slots) { empty_context }
      parked = @slot_contexts[other]
      longer = [@position, parked.position].max
      # The state of passes two and three has no region: it stays in place.
      @main.active[0...-1].each { |g,ctx,_| g.swap_slot(ctx,other,longer) }
      @slot_contexts[other] = live_context
      load_context(parked)
    end

    # The token history of the sequence in a device region.
    def slot_tokens(region)
      return @tokens if region.zero?
      @slot_contexts&.[](region)&.tokens || []
    end

    # The position of the sequence in a device region.
    def slot_position(region)
      return @position if region.zero?
      @slot_contexts&.[](region)&.position || 0
    end

    # Apply a pending commit before anything else reads the live state.
    def flush_deferred
      return unless @deferred_restore
      view = @deferred_view
      Compute.check(Compute.run_chain(view.chain,view.active.size-1,@deferred_restore))
      @deferred_restore = nil
    end

    def active_weight_bytes(gguf: false) = @active.sum { |g,_,_| g.active_weight_bytes(gguf:gguf) }

    # Widths of #step_batch, empty unless opened with batched: true.
    def batch_widths = @main.active.map { |g,_,_| g.batch_widths }.reduce(:&)

    # One decode step for each of 2-8 resident sequences at once. rows:
    # [[region, id], ...] or [[region, id, sampling], ...] with distinct
    # device regions (0 is the live sequence). A row's sampling sets its
    # penalty strengths (default: those of #sampling=). Every weight is read
    # once for all rows. Returns each row's candidates, as #step does for the
    # live sequence alone.
    def step_batch(rows)
      raise 'pending verification' if @pending || @pending_segments
      regions, ids, samplings = rows.map { |r,id,s| [r,id,s] }.transpose
      raise ArgumentError, "no batch schedule for #{rows.size} rows" unless batch_widths.include?(rows.size)
      raise ArgumentError, 'batch rows need distinct regions' unless regions.uniq.size == regions.size
      raise ArgumentError, 'invalid region' unless regions.all? { |r| r.between?(0,slots-1) }
      raise ArgumentError, 'batched decode takes token ids, not image tokens' if ids.any?(&:negative?)
      flush_deferred
      @slot_contexts ||= Array.new(slots) { empty_context }
      contexts = regions.map { |r| r.zero? ? live_context : @slot_contexts[r] }
      raise RangeError, 'input exceeds context' if contexts.any? { |c| c.position >= @main.capacity }
      unless @batch_regions == regions
        Profile.time('step/host regions') { @main.active.each { |g,_,arena| g.write_batch_rows(arena,regions) } }
        @batch_regions = regions
        @segment_regions = nil
      end
      histories = contexts.map { |c| c.history || @fresh_history }
      histories = Profile.time('step/host inputs') { @embedding.write_batch_inputs(@main.active,ids,histories) }
      positions = contexts.map(&:position).pack('L<*')
      @main.active.each { |g,_,arena| arena[g.position*4,positions.bytesize] = positions }
      contexts.each { |c| raise 'rotary positions out of step' unless c.rope.size == c.position }
      Profile.time('step/host rope') { Qwen4Embedding.write_rope(@main.active,contexts.zip(ids).map { |c,id| c.rope.append([id]) }.join) }
      if @penalty_history
        settings = samplings.map { |s| s ? [s.presence_penalty, s.repetition_penalty] : @penalty_settings }
        graph,_,arena = @active.last
        penalties = Profile.time('step/host penalties') { graph.write_penalty_rows(arena,contexts.map(&:penalty_history),ids,settings) }
      end
      # Each row's language phase belongs to its own sequence.
      graph,_,arena = @active.last
      graph.write_langfix_rows(arena,contexts.map(&:langfix_phase),ids) if graph.langfix?
      Profile.time("step/rows #{rows.size}/gpu") { run(Qwen4PromptGraph::BATCH_MODES.fetch(rows.size),true,view:@main) }
      Profile.time('step/host after') do
        contexts.each_with_index do |c,i|
          c.tokens&.push(ids[i])
          c.position += 1
          c.history = histories[i]
          c.penalty_history = penalties[i] if penalties
          if regions[i].zero?
            @position = c.position
            @penalty_history = c.penalty_history
            @embedding.restore(c.history)
          end
        end
      end
      graph,_,arena = @active.last
      bytes = @candidates*8
      rows.size.times.map { |i| arena[graph.output*4+i*bytes,bytes] }
    end

    # Layouts [sequences, rows each] of #verify_segments, empty unless
    # opened with batched: true (Qwen4VerifierGraph::SEGMENT_MODES).
    def segment_layouts = @main.active.map { |g,_,_| g.respond_to?(:segment_layouts) ? g.segment_layouts : [] }.reduce(:&)

    # The penalty history of the sequence in a device region.
    def slot_penalty_history(region)
      return @penalty_history if region.zero?
      @slot_contexts&.[](region)&.penalty_history
    end

    # Batch speculation: verify a block of inputs (anchor first, as #verify)
    # for each of several resident sequences in one pass over the weights.
    # segments: [[region, ids, sampling], ...] with distinct regions, one
    # per segment of a layout from #segment_layouts; every block has that
    # layout's width. Returns each segment's rows (candidates after each
    # input). Commit with #commit_segments before anything else runs.
    def verify_segments(segments)
      raise 'pending verification' if @pending || @pending_segments
      regions, blocks, samplings = segments.map { |r,ids,s| [r,ids,s] }.transpose
      width = blocks.first.size
      layout = [segments.size,width]
      mode = Qwen4VerifierGraph::SEGMENT_MODES.fetch(layout) { raise ArgumentError, "no segment schedule for #{layout.inspect}" }
      raise ArgumentError, "no segment schedule for #{layout.inspect}" unless segment_layouts.include?(layout)
      raise ArgumentError, 'segments need equal widths' unless blocks.all? { |b| b.size == width }
      raise ArgumentError, 'segments need distinct regions' unless regions.uniq.size == regions.size
      raise ArgumentError, 'invalid region' unless regions.all? { |r| r.between?(0,slots-1) }
      raise ArgumentError, 'batch speculation takes token ids, not image tokens' if blocks.flatten.any?(&:negative?)
      # A deferred segment commit of the same segments runs with this pass:
      # it reads only its own segment table, which nothing below rewrites.
      flush_deferred unless @deferred_restore == Qwen4VerifierGraph::SEGMENT_COMMIT && @segment_regions == [layout,regions]
      @slot_contexts ||= Array.new(slots) { empty_context }
      contexts = regions.map { |r| r.zero? ? live_context : @slot_contexts[r] }
      raise RangeError, 'verification exceeds context' if contexts.any? { |c| c.position+width > @capacity }
      contexts.each { |c| raise 'rotary positions out of step' unless c.rope.size == c.position }
      unless @segment_regions == [layout,regions]
        Profile.time('step/host regions') { @main.active.each { |g,_,arena| g.write_segment_rows(arena,layout,regions) } }
        @segment_regions = [layout,regions]
        @batch_regions = nil
      end
      ids = blocks.flatten
      # Each row's PLE hash, penalty history and language phase continue its
      # own sequence through the rows before it in its segment.
      histories, penalties, phases = [], [], []
      contexts.zip(blocks) do |c,block|
        history = c.history || @fresh_history
        penalty = c.penalty_history
        phase = c.langfix_phase&.dup
        block.each do |id|
          histories << history
          penalties << penalty
          phases << phase
          history = @embedding.history_after(history,[id])
          penalty = (penalty + [id]).last(Sampling::HISTORY) if penalty
        end
      end
      Profile.time('step/host inputs') { @embedding.write_batch_inputs(@main.active,ids,histories) }
      positions = contexts.flat_map { |c| (c.position...c.position+width).to_a }.pack('L<*')
      @main.active.each { |g,_,arena| arena[g.position*4,positions.bytesize] = positions }
      Profile.time('step/host rope') { Qwen4Embedding.write_rope(@main.active,contexts.zip(blocks).map { |c,block| c.rope.append(block) }.join) }
      graph,_,arena = @active.last
      if @penalty_history
        settings = samplings.flat_map { |s| [s ? [s.presence_penalty, s.repetition_penalty] : @penalty_settings]*width }
        Profile.time('step/host penalties') { graph.write_penalty_rows(arena,penalties,ids,settings) }
      end
      graph.write_langfix_rows(arena,phases,ids) if graph.langfix?
      @pending_segments = [regions,contexts,blocks]
      Profile.time("step/segments #{layout.join('x')}/gpu") { run(mode,true,view:@main) }
      bytes = @candidates*8
      out = arena[graph.output*4,ids.size*bytes]
      blocks.each_index.map { |s| width.times.map { |i| out.byteslice((s*width+i)*bytes,bytes) } }
    end

    # Keep counts[s] (at least one) of each segment's verified inputs.
    # defer: run the commit with the next target pass, as #commit does.
    def commit_segments(counts, defer: false)
      raise 'no pending segments' unless @pending_segments
      regions, contexts, blocks = @pending_segments
      width = blocks.first.size
      raise ArgumentError, 'one count per segment' unless counts.size == regions.size
      raise RangeError, 'invalid accepted prefix' unless counts.all? { |n| n.between?(1,width) }
      table = regions.each_with_index.map { |r,s| [r,s*width,counts[s]] }
      @main.active[0...-1].each { |g,_,arena| g.write_segment_commit(arena,table) }
      if defer
        @deferred_restore, @deferred_view = Qwen4VerifierGraph::SEGMENT_COMMIT, @main
      else
        run(Qwen4VerifierGraph::SEGMENT_COMMIT,false,view:@main)
      end
      contexts.each_with_index do |c,s|
        kept = blocks[s].first(counts[s])
        c.position += kept.size
        c.rope.truncate(c.position)
        c.history = @embedding.history_after(c.history || @fresh_history,kept)
        c.penalty_history = (c.penalty_history + kept).last(Sampling::HISTORY) if c.penalty_history
        kept.each { |id| c.langfix_phase.consume(id) } if c.langfix_phase
        c.tokens&.concat(kept)
        next unless regions[s].zero?
        @position = c.position
        @penalty_history = c.penalty_history
        @embedding.restore(c.history)
      end
      @pending_segments = nil
    end

    def prefill(ids)
      raise 'pending verification' if @pending
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      offset = 0
      widths = [[@batch,1]] + @active.first.first.tail_modes + [[1,0]]
      if @view.equal?(@looped)
        rows = @active.map { |g,_,_| g.pass.positive? ? g.prefill_rows : @batch }.min
        widths = widths.select { |width,_| width <= rows }
      end
      widths.each do |width,mode|
        while offset+width <= ids.size
          Profile.time("turn/prefill/width #{width}") { forward(ids.slice(offset,width),mode,false) }
          yield(@position-width,width) if block_given?
          offset += width
        end
      end
    end

    def accumulate_prefill_times(sums)
      @active[0...-1].each do |graph,ctx,_|
        graph.prompt_times(ctx).each { |name,ms| sums[name] += ms }
      end
    end

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each do |graph,ctx,_|
        graph.verification_times(ctx,width).each { |name,ms| sums[name] += ms }
      end
      sums
    end

    def draft_buffers
      taps = @active.filter_map { |g,ctx,_| [ctx,g.tap] if g.tap }
      raise 'expected five target feature taps' unless taps.size==5
      head,ctx, = @active.last
      taps + [[ctx,head.head_weight]]
    end

    def features(count)
      if @pending_prompt_features
        Compute.check(Compute.run_chain(@chain,@active.size-1,Qwen4VerifierGraph::PROMPT_FEATURES))
        @pending_prompt_features = false
      end
      layers = @active.filter_map { |g,_,arena| arena[g.tap*4,count*8192] if g.tap }
      raise 'expected five target feature taps' unless layers.size==5
      count.times.map { |i| layers.map { |data| data.byteslice(i*8192,8192) }.join }.join
    end

    # Rows describe the distribution AFTER each input (anchor first). Keep
    # the sampled replacement or bonus pending as the next round's anchor.
    def verify(ids, minimum_keep: 0)
      raise 'pending verification' if @pending || @pending_segments
      mode = Qwen4VerifierGraph::WIDTH_MODES.fetch(ids.size)
      raise RangeError, 'verification exceeds context' if @position+ids.size > @capacity
      raise RangeError, 'invalid minimum prefix' unless minimum_keep.between?(0,ids.size)
      @pending = [@position,@embedding.checkpoint,ids.dup,minimum_keep]
      forward(ids,mode,true,checkpoint:minimum_keep.zero?)
    end

    def commit(count, defer: false)
      raise 'no pending verification' unless @pending
      pos, history, ids, minimum_keep = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(minimum_keep,ids.size)
      # Width-1 verification is a decode step, which updates the state itself.
      if count < ids.size || ids.size > 1
        restore = count.zero? ? Qwen4VerifierGraph::RESTORE : Qwen4VerifierGraph::COMMIT_MODES.fetch(count)
        if defer
          @deferred_restore, @deferred_view = restore, @view
        else
          run(restore,false)
        end
        @position = pos+count
        @rope.truncate(@position)
        @embedding.restore(history)
        # KV and pooled-key rows are indexed by absolute position. The causal
        # bound hides the discarded suffix until new tokens overwrite it.
        count.times { |i| @embedding.advance_history(ids[i]) }
      end
      @penalty_history = (@penalty_history + ids.first(count)).last(Sampling::HISTORY) if @penalty_history
      count.times { |i| @langfix_phase.consume(ids[i]) } if @langfix_phase
      @tokens&.concat(ids.first(count))
      @pending = nil
    end

    def step(id)
      raise 'pending verification' if @pending || @pending_segments
      forward([id],0,true).first
    end

    # Read the complete vocabulary after a scalar step for parity checks.
    def audit_logits
      graph,ctx,arena = @active.last
      Compute.check(Compute.run_chain([ctx],1,Qwen4VerifierGraph::SAVE))
      arena[graph.raw_logits*4,graph.vocab_size*4]
    end

    private

    def empty_context = SlotContext.new(@tokens && [], 0, RotaryPositions.new(@images), @initial_history || @fresh_history,
                                        @penalty_history && [], nil, 1)

    def live_context = SlotContext.new(@tokens, @position, @rope, @embedding.checkpoint, @penalty_history, @langfix_phase, @view.loops)

    def load_context(c)
      @tokens, @position, @rope, @penalty_history, @langfix_phase = c.tokens, c.position, c.rope, c.penalty_history, c.langfix_phase
      use(c.loops == 1 ? @main : @looped)
      @embedding.restore(c.history || @initial_history || @fresh_history)
      @pending_prompt_features = false
    end

    def run(mode,head,checkpoint:false,view:@view)
      # A deferred commit runs with this pass if it covers the same groups.
      flush_deferred unless view.equal?(@deferred_view)
      Compute.check(Compute.run_target(view.chain,view.active.size,head ? 1 : 0,mode,@deferred_restore || -1,checkpoint ? 1 : 0))
      @deferred_restore = nil
    end

    def forward(ids,mode,head,checkpoint:false)
      raise RangeError, 'input exceeds context' if @position+ids.size > @capacity
      @embedding.write_inputs(@active,ids,@images)
      positions = (@position...@position+ids.size).to_a.pack('L<*')
      @active.each do |g,_,arena|
        next if !head && g==@active.last.first
        arena[g.position*4,positions.bytesize] = positions
      end
      raise 'rotary positions out of step' unless @rope.size == @position
      Qwen4Embedding.write_rope(@active,@rope.append(ids),head:head)
      # Penalties and the language phase see <|image_pad|> for image tokens.
      plain = @images ? Images.plain(ids) : ids
      if @penalty_history
        if head
          graph,_,arena = @active.last
          history = graph.write_penalty_history(arena,@penalty_history,plain,*@penalty_settings)
          @penalty_history = history unless @pending
        else
          @penalty_history = (@penalty_history + plain.last(Sampling::HISTORY)).last(Sampling::HISTORY)
        end
      end
      if head && @langfix_phase
        graph,_,arena = @active.last
        # Verification may cross </think> in a suffix that is later rejected.
        phase = @pending ? @langfix_phase.dup : @langfix_phase
        graph.write_langfix_phase(arena,phase,plain)
      end
      run(mode,head,checkpoint:checkpoint)
      @pending_prompt_features = mode == 1 && @batch > Qwen4VerifierGraph::TAIL_WIDTH
      @tokens&.concat(ids) unless @pending
      @position += ids.size
      return unless head
      graph,_,arena = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| arena[graph.output*4+i*bytes,bytes] }
    end
  end
end
