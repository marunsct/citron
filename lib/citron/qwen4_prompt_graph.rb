require_relative 'qwen4'
require_relative 'slot_rows'

module Citron
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    LOOP_MIXERS = [15,19,23,27].freeze

    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    #
    # loop_context: with an adapter, let each request choose one pass or
    # three. The groups of passes two and three then hold the state of one
    # sequence of up to loop_context tokens and take at most LOOP_BATCH rows
    # of a prompt at once, whatever the other groups do. The last pass ends by
    # writing its output over the first one's, which is where the layers
    # after the loop read their input, so leaving those groups out of a run
    # gives the ordinary model (Qwen4Verifier#loops=).
    LOOP_BATCH = 128
    def self.groups(model, layers, capacity, batch, taps: nil, looped: nil, loop_context: nil, **options)
      raise ArgumentError, 'looping on request needs an adapter' if loop_context && !looped
      if looped && (layers.to_a != (0...40).to_a ||
          model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.hyper_connection.count','qwen4exp.expert_count') != [2048,4,256])
        raise ArgumentError, '--looped requires the 40-layer, four-stream Qwen4-35B-A3B'
      end
      options[:taps] = taps if taps
      options[:adapter] = looped if looped
      options[:loop_tile] = true if loop_context
      sections = looped ? [[0...12,1],[12...28,3],[28...40,1]] : [[layers,1]]
      groups = []
      exit = nil
      sections.each do |section,visits|
        slices = []
        section.each do |layer|
          if slices.empty? || slices.last.size == 8 || (looped && LOOP_MIXERS.include?(layer)) ||
             (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
            slices << []
          end
          slices.last << layer
        end
        anchor = groups.last
        slices = slices.flat_map { |slice| build_slice(model,slice,capacity,batch,options,visits,loop_context) }
        passes = slices.transpose
        passes.each_with_index do |pass,i|
          if i.positive?
            # The entry uses the prelude output. All four mixers read the previous pass's exit.
            pass.each { |g| g.reference = groups.last }
            pass.first.reference = anchor
          end
          groups.concat(pass)
        end
        next unless loop_context
        passes.first.first.source = exit if exit
        exit = nil
        if visits > 1
          exit = passes.first.last
          passes.last.last.handoff = exit
        end
      end
      bytes = groups.map(&:scratch_bytes).compact.max
      # The later passes of a loop on request keep their scratch in the arena.
      groups.each { |g| g.workspace_bytes = bytes if g.scratch_bytes } if bytes
      groups
    end

    def self.build_slice(model,slice,capacity,batch,options,visits,loop_context=nil)
      copies = []
      split = (slice.size+1)/2
      begin
        visits.times do |pass|
          # Later visits share weights and reserve their state after the previous visit.
          args = options
          if pass.positive?
            args = options.merge(pass:pass,owner:copies.first,start:copies.last.arena_bytes/4)
            args[:taps] = [] if options[:taps]
          end
          size, width = capacity, batch
          if pass.positive? && loop_context
            size, width = [capacity,loop_context].min, [batch,LOOP_BATCH].min
            args = args.except(:batch_rows,:loop_tile).merge(slots:1)
            args[:loop_mode] = copies.first.tail_modes.to_h.fetch(width) if width < batch
          end
          graph = new(model,slice,size,batch:width,checkpoints:false,**args)
          break if graph.arena_bytes > 0xffff_ffff
          if graph.ple_input && graph.ple_input >> 30 == 1
            i = slice.index { |layer| model.metadata.fetch('qwen4exp.ple.layers').include?(layer) }
            if i && i.positive?
              split = i
              break
            end
          end
          copies << graph
        end
        if copies.size == visits
          copies.first.storage_bytes = copies.last.arena_bytes if visits > 1
          return [copies]
        end
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      [slice.take(split),slice.drop(split)].flat_map { |half| build_slice(model,half,capacity,batch,options,visits,loop_context) }
    end

    attr_writer :reference
    attr_reader :scratch_bytes, :tail_modes, :pass
    # The most prompt rows one dispatch of this group takes.
    def prefill_rows = @batch

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    # A cached graph (the server's) serves prompts of every length, so its
    # short tail takes fixed widths 16, 8 and 4 instead of the first
    # prompt's remainder: a 48-token prompt runs as 32+16 rather than, say,
    # 32+7+7+1+1, and how later prompts are split no longer depends on which
    # prompt recorded the graphs.
    CACHED_SHORT_TAILS = [[16,21],[8,38],[4,39]].freeze

    # loop_tile adds the width that a loop on request prefills with.
    def self.tail_modes(batch, tokens=nil, cached:false, loop_tile:false)
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens && !cached ? tokens%batch%32 : 0
      modes = [[bulk,20],[32,14],[short,21]]
      modes.concat(CACHED_SHORT_TAILS) if cached
      # A 2048-row server takes the same tiles as a 4096-row one below that.
      modes.concat([[1024,26],[512,29],[256,27],[128,30]]) if cached && batch == 2048
      modes << [LOOP_BATCH,30] if loop_tile
      modes = modes.select { |width,_| width>1 && width<batch }
      return cached || loop_tile ? modes.uniq(&:first).sort_by { |width,_| -width } : modes unless batch == 4096 && tokens
      # A cached graph outlives its first prompt. Keep the largest aligned
      # remainder and progressively smaller tiles to avoid repeated 32-row runs.
      modes.concat([[batch-128,25],[1024,26],[256,27]])
      # Keep every aligned remainder on matrix kernels, without changing the
      # short schedules or recording extra commands for one-shot generation.
      modes.concat([[2048,28],[512,29],[128,30]]) if cached
      modes.uniq(&:first).sort_by { |width,_| -width }
    end

    # Batched decode across resident slots: one extra mode per width, each
    # row a decode step of another sequence (see #build_batch_schedules).
    BATCH_MODES = (2..8).to_h { |width| [width,29+width] }.freeze

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,cached:false,adapter:nil,pass:0,batch_rows:false,loop_tile:false,loop_mode:nil,**options)
      @batch_rows_enabled = batch_rows
      @pass, @loop_mode = pass, loop_mode
      @tail_modes = self.class.tail_modes(batch,prompt_tokens,cached:cached,loop_tile:loop_tile)
      @shared_scratch = batch >= 1024 && !layers.empty?
      @retain_output = adapter && (layers.last == 11 || (layers.last == 27 && pass < 2))
      if pass.positive?
        @bridge = 'workspace_entry' if layers.first == 12
        @bridge = "mixer.#{layers.first}" if LOOP_MIXERS.include?(layers.first)
      end
      super(model,layers,capacity,batch:batch,**options)
      prepare_loop_bridge(adapter,pass) if @bridge
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    def prepare_loop_bridge(adapter,pass)
      entry = @bridge == 'workspace_entry'
      @bridge_data = {}
      load = lambda do |name|
        data = adapter.fetch(name)
        addr = reserve(data.bytesize/4)
        @bridge_data[addr] = data
        addr
      end
      @ref_row = reserve(@batch*8192)
      temp = [reserve(@batch*(entry ? 16384 : 8192)),reserve(@batch*128),reserve(@batch*8192)]
      norm_s = load.call(entry ? 'workspace_entry.norm_s.weight' : "#{@bridge}.norm.weight")
      norm_a = entry ? load.call('workspace_entry.norm_a.weight') : 0
      matrices = entry ? %w[entry_a_t entry_b_t] : %w[mix_a_t mix_b_t]
      gates = entry ? %w[gs_tanh gm_tanh] : %w[one_plus_dkappa_tanh gamma_tanh]
      @bridge_args = [entry ? 1 : 0,@input,@ref_row,*temp,norm_s,norm_a,
                      *matrices.map { |n| load.call("#{@bridge}.#{n}") },
                      *gates.map { |n| load.call("pass.#{pass}.#{@bridge}.#{n}") }]
      @bridge_kernel = prompt_kernel('qwen4_loop')
    end

    def record_input_transform(ctx,width)
      return unless @bridge
      Compute.link(ctx,@reference.ctx,@ref_row*4,@reference.output*4,width*8192*4)
      # Normalize four streams, project 8192 (or 16384) → 128 → 8192,
      # then apply the per-stream RMS match and learned residual gates.
      [4,8,512,4].each_with_index do |groups,phase|
        args = [phase,*@bridge_args].pack('L*').ljust(64, "\0")
        Compute.record_grid(ctx,@bridge_kernel,args,groups,width,1)
      end
    end

    # What the layers after the loop read (see .groups).
    def record_aux_outputs(ctx,width)
      super
      Compute.link(ctx,ctx,@handoff.output*4,@output*4,width*input_width*4) if @handoff
    end

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    # One schedule per width 2-8 whose rows are decode steps of different
    # sequences, each in its own slot region. Weight-reading kernels serve
    # all rows at once, as in verification; per-sequence state goes through
    # generic per-row records (moved by SlotRows when the rows' regions
    # change) or, in the fused DeltaNet, pool-selection and sparse attention
    # kernels, through the slot table. Each width keeps its own records.
    def build_batch_schedules
      return unless @batch_rows_enabled
      slot_table # reserved with the graph, before its arena is sized
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      prefixes, @param_prefixes = @param_prefixes, nil
      @batch_rows = {}
      @batching = true
      begin
        BATCH_MODES.each_key do |width|
          next if width > full.first
          @batch = width
          @expert_order = nil
          yield
          mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
          @batch_rows[width] = [@prompt_base,@prompt_params,@prompt_dispatches]
        end
      ensure
        @batching = false
        @param_prefixes = prefixes
        @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
      end
    end

    public

    def batch_widths = @batch_rows ? @batch_rows.keys : []

    # Point batch rows at slot regions: row r of every width reads and writes
    # region regions[r]. Writes the host side; each batch run uploads it.
    def write_batch_rows(arena, regions)
      schedule = @batch_rows.fetch(regions.size)
      params, = SlotRows.new(@slot_buffers).relocate([schedule],regions,generic_row_kernel)
      arena[schedule[0]*4,params.bytesize] = params
      arena[slot_table*4,regions.size*4] = regions.pack('L*')
    end

    private

    # Generic prompt shaders take one params record per row.
    def generic_row_kernel
      names = (0...KERNELS.size).map { |k| prompt_shader(k) } + ['decode_qwen4_prompt_rows']
      ->(kernel) { kernel.is_a?(Integer) && names.include?(@prompt_kernels.key(kernel)&.first) }
    end

    def relocate_extra_schedules(resolve)
      @tails&.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
      @batch_rows&.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @bridge_data&.each { |addr,data| arena[addr*4,data.bytesize] = data }
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
      @batch_rows&.each_value { |base,params,_| arena[base*4,params.bytesize] = params }
      arena[slot_table*4,SELECT_ROWS*4] = "\0"*(SELECT_ROWS*4) if @batch_rows
    end

    def extra_transfer_ranges
      return super unless @batch_rows
      super + [[slot_table,SELECT_ROWS]] + @batch_rows.values.map { |base,params,_| [base,params.bytesize/4] }
    end

    def record_extra_schedules(ctx,previous,readback)
      if @loop_mode
        # The other groups take this many rows as a tail, in a mode of its
        # own, and one submission names one mode for its whole chain.
        Compute.check(Compute.begin_extra(ctx,@loop_mode-2))
        record_prompt_rows(ctx,previous,@batch,@prompt_dispatches)
        record_aux_outputs(ctx,@batch)
        Compute.check(Compute.finish(ctx))
      end
      @tails&.each do |mode,(width,_,_,dispatches)|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      @batch_rows&.each do |width,(base,params,dispatches)|
        Compute.check(Compute.begin_extra(ctx,BATCH_MODES.fetch(width)-2))
        # The rows' slot regions (table and relocated records) change only
        # when a sequence joins or leaves; the host keeps them current.
        Compute.inputs(ctx,[[slot_table*4,width*4],[base*4,params.bytesize]])
        record_prompt_rows(ctx,previous,width,dispatches)
        # A drafter reads each row's target features (#inject_rows).
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    # Largest first; a temporary goes below a placed one only if their
    # lifetimes are disjoint in SPANS and in each of OTHERS (see Graph).
    def pack_temporaries(spans, base, others = [])
      locations = {}
      regions = []
      overlap = ->(x, y) { x && y && x.first <= y.last && y.first <= x.last }
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      stop = base
      spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.each do |addr,(first,last)|
        size = @temporary.fetch(addr)
        start = base
        regions.each do |offset,limit,from,to,other|
          next if (last < from || first > to) && others.none? { |o| overlap.(o[addr], o[other]) }
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,first,last,addr])
        locations[addr] = start
        stop = [stop,finish].max
      end
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # Pipelines sharing the same tensor layout share one specialization. The
    # primary decode pipeline is created before its layout is available.
    def workspace_masks
      return @workspace_masks if @workspace_masks
      kernels = @prompt_kernels.invert
      variants = @variants.invert
      primary = [decode_shader, attention_shader, 'prepare']
      masks = {}
      @workspace_sources = {}
      bind = lambda do |op, words|
        id = op.first
        shared = words.each_index.sum { |i| words[i] >> 30 == 1 ? 1 << i : 0 }
        if id.zero? || (masks.key?(id) && masks[id].last != shared)
          shader, formats = kernels[id]
          shader ||= primary[id] || 'tile_matvec'
          formats ||= variants[id]
          variant = prompt_kernel(shader, formats, storage: shared)
          @workspace_sources[variant] = id
          op[0] = id = variant
        end
        masks[id] = [0xffff ^ shared, shared]
      end
      @dispatches.each { |op| bind.call(op,op[2]) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last),
                   *(@batch_rows || {}).values.map(&:last),*(@segment_rows || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| bind.call(op,op[1].unpack('L16')) }
      end
      @workspace_masks = masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries
      pins = super - [@input,@output]
      pins << @output if @retain_output
      pins << @input if @bridge
      pins
    end
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def pinned_temporaries
      @shared_scratch ? super - [@ple_input] : super
    end

    def pack_temporaries(spans,base,others = [])
      spans.fetch(@ple_input)[0] = 0 if @shared_scratch && @ple_input
      super
    end

    def build_prompt_schedule
      super
      build_tail_schedules { super }
      build_batch_schedules { super }
    end
  end
end
