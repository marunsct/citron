require_relative 'compute'
require_relative 'weights'

module Citron
  # A five-layer DFlash2 forecast reads confirmed target K/V from the ring.
  # Each layer puts its provisional K/V in the eight slots following the ring.
  #
  # With several resident slots every ring is slot-major (region r at
  # base + r*RING_WORDS), like the target's per-sequence buffers. Forecasts,
  # snapshots and single-sequence injections use region 0, the live
  # sequence; #swap_slot exchanges regions in VRAM, and #inject_rows feeds
  # one batched target step's rows to each row's own region.
  class DraftGraph
    SELECTOR_TABLES = %w[selector_predecessor.weight selector_successor.weight].freeze
    MATRIX_FORMAT = {'BF16'=>16, 'Q8_0'=>40, 'Q6_K'=>46}.freeze
    RING_WORDS = (2048+8)*128
    # Injection params: pos, rows, first, source row, 0, per-row flag, 0, 0,
    # then eight per-row positions, ring offsets and source rows. The
    # per-row flag is 1 for per-row positions and rings, 2 for per-row
    # source rows as well.
    INJECT_WORDS = 32
    # Forecast params: pos, rows, first, anchor, rows per segment (0 for one
    # sequence), 0, 0, 0, then per segment (eight entries each) its position,
    # first position, ring offset and anchor (#lattice_segments).
    PARAM_WORDS = 40
    attr_reader :taps, :slots

    def initialize(path,width,target:nil,slots:1)
      @model = GGUF.new(path)
      meta = @model.metadata
      @taps = meta.fetch('dflash.target_layers')
      @mask = meta.fetch('tokenizer.ggml.mask_token_id')
      expected = {'block_count'=>5,'block_size'=>8,'embedding_length'=>2048,'feed_forward_length'=>6144,
                  'attention.head_count'=>16,'attention.head_count_kv'=>2,'attention.sliding_window'=>2048,
                  'attention.sliding_window_pattern'=>[1]*5,'attention.causal'=>1,'conv_kernel_size'=>2,
                  'conv_group_size'=>16,'selector_rank'=>256,'selector_top_k'=>16,'rope.freq_base'=>1e7,
                  'target_feature'=>'hc_mixed','attention.key_length'=>128,'attention.value_length'=>128,
                  'rope.dimension_count'=>128}
      raise 'unsupported DFlash2 architecture' unless expected.all? { |k,v| meta["dflash.#{k}"]==v } &&
        meta['general.architecture']=='dflash' && @taps.size==5 && @taps==@taps.uniq.sort &&
        (meta.fetch('dflash.attention.layer_norm_rms_epsilon')-1e-6).abs<1e-12 && [2,4,8].include?(width)
      unless @model.tensors.fetch('fc.weight').type=='Q8_0'
        raise ArgumentError, 'Citron DFlash2 requires a Q8_0 drafter with BF16 selector tables'
      end
      @vocab = meta.fetch('tokenizer.ggml.tokens').fetch(:array_length)
      raise 'invalid draft vocabulary' unless @vocab.between?(16,262140) && (@vocab%4).zero? && @mask.between?(0,@vocab-1)
      @embedding_model = @model.tensors.key?('token_embd.weight') ? @model : target
      raise 'the draft needs target embeddings' unless @embedding_model
      @head = @model.tensors['output.weight'] || target&.tensors&.fetch('output.weight')
      raise 'the draft needs a target output projection' unless @head
      @shared_head = target && %w[Q8_0 Q6_K].include?(@head.type) &&
        (!@model.tensors.key?('output.weight') || matching_head?(target))
      validate_weights
      raise ArgumentError, 'slots must be a positive integer' unless slots.is_a?(Integer) && slots.positive?
      @width = width
      @slots = slots
      # Host half of each region's ring: [first, next position]. Region 0's
      # pair is @first and @next_pos.
      @regions = Array.new(slots) { [nil,nil] }
      @words = 0
      @weights = {}
      @model.tensors.each do |name,t|
        next if name=='token_embd.weight' || SELECTOR_TABLES.include?(name) || (name=='output.weight' && @shared_head)
        size = Weights.row_size(t)*t.dims.drop(1).reduce(1,:*)
        @weights[name] = reserve((size+3)/4)
      end
      if !@model.tensors.key?('output.weight') && !@shared_head
        @private_head_model = target
        @weights['output.weight'] = reserve(Weights.row_size(@head)*@vocab/4)
      end
      @params = reserve(PARAM_WORDS)
      @inject_params = reserve(INJECT_WORDS)
      @features = reserve(32*10240)
      @input = reserve(width*2048)
      @result = reserve((width-1)*272)
      @kv = Array.new(5) { Array.new(2) { reserve(slots*RING_WORDS) } }
      @swap_scratch = reserve(2048*128) if slots > 1
      @hidden,@norm,@convolved,@proj = Array.new(4) { reserve(32*2048) }
      @dynamic = reserve(width*512)
      @q = reserve(width*2048)
      # Of each layer, as an injection computes those of all at once.
      @k,@v = Array.new(2) { Array.new(5) { reserve(32*256) } }
      @tiles = reserve(width*16*64*130)
      @ff = reserve(width*6144)
      @qx = reserve(32*10240/32*10)
      @logits = reserve(width*@vocab)
      @lists = Array.new(2) { reserve((width-1)*((@vocab+255)/256)*32) }
      @gate = reserve(width*256)
    end

    # GPU memory it takes; the selector tables stay in the host's.
    def arena_bytes = @words*4

    def run(buffers:nil, lifetime:nil)
      @buffers = buffers
      raise 'missing shared draft buffers' if (@shared_head && !buffers) || (buffers && buffers.size!=6)
      @kernels = {}
      @first = @next_pos = @pending_injection = nil
      @regions = Array.new(@slots) { [nil,nil] }
      code = File.expand_path('../../build/dflash2.spv',__dir__)
      profile = ENV['CITRON_PROFILE_DRAFT']=='1'
      @profile_labels = [] if profile
      Compute.open(arena_bytes,code,profile_decode:profile,host_table_bytes:2*@vocab*512,
                   parent:buffers&.first&.first,shared_buffers:buffers ? 6 : 0, lifetime:lifetime) do |ctx,upload|
        @ctx = ctx
        buffers&.each_with_index { |(source,_),i| Compute.check(Compute.bind_shared_buffer(ctx,2+i,source)) }
        File.open(@model.path,'rb') do |io|
          @weights.each do |name,offset|
            if name=='output.weight' && @private_head_model
              File.open(@private_head_model.path,'rb') { |f| Weights.load(f,@head,upload+offset*4,false) }
              next
            end
            t = @model.tensors.fetch(name)
            compact = %w[Q8_0 Q6_K].include?(t.type)
            Weights.load(io,t,upload+offset*4,false,tile_words:compact ? :compact : nil)
          end
        end
        @embedding = Weights::MappedRows.new(@embedding_model.path,@embedding_model.tensors.fetch('token_embd.weight'))
        lifetime&.defer { @embedding.close }
        mask = @embedding.gather([@mask])
        @mask_row = mask
        upload[(@input+2048)*4,(@width-1)*8192] = mask*(@width-1)
        Compute.check(Compute.upload(ctx))
        ranges = [[@params,PARAM_WORDS],[@inject_params,INJECT_WORDS],[@input,@width*2048],[@result,(@width-1)*272]]
        ranges << [@features,32*10240] unless buffers
        @state_ranges = @kv.flatten.map { |offset| [offset,2048*128] } if lifetime
        @host = Compute::TransferArena.new(ctx,ranges + (@state_ranges || []))
        # The GPU reads just 16 candidate rows per position from each selector
        # table. Use cached host-visible storage for those sparse reads.
        table = Compute.host_table_offset(ctx)
        @table_word = table/4
        File.open(@model.path,'rb') do |io|
          SELECTOR_TABLES.each_with_index do |name,i|
            dest = Compute.mapped(ctx) + table + i*@vocab*512
            Weights.load(io,@model.tensors.fetch(name),dest,false)
          end
        end
        @chain = [ctx]
        record_forecast
        if profile
          @forecast_labels = @profile_labels
          @profile_labels = nil
          @gpu_times = "\0" * (@forecast_labels.size*8)
        end
        Compute.check(Compute.finish(ctx))
        [8,32].each_with_index do |batch,i|
          Compute.check(Compute.begin_extra(ctx,i))
          record_injection(batch)
          Compute.check(Compute.finish(ctx))
        end
        Compute.record_state_transfers(ctx,@state_ranges) if lifetime
        yield self
      ensure
        @embedding&.close unless lifetime
      end
    end

    def inject(pos,n,data=nil,source_row:0,defer:false)
      raise 'unconsumed draft features' if @pending_injection
      raise 'invalid feature batch' unless pos>=0 && n.between?(1,32) && source_row>=0
      if @buffers
        raise 'expected resident feature taps' if data
      else
        raise 'invalid feature rows' unless data&.bytesize==n*40960
        @host[@features*4,data.bytesize] = data
      end
      raise 'nonconsecutive draft features' if @next_pos && pos!=@next_pos
      @first ||= pos
      @host[@inject_params*4,24] = [pos,n,@first,source_row,0,0].pack('L6')
      mode = n<=8 ? 2 : 3
      if defer
        @pending_injection = mode
      else
        Compute.check(Compute.run_chain(@chain,1,mode,true))
      end
      @next_pos=pos+n
    end

    # Feed the rows of one batched target step (Qwen4Verifier#step_batch) to
    # the drafters of their sequences: rows is [[region, position], ...] in
    # row order, at most eight, with distinct regions. Runs at once, before
    # the next target step overwrites the feature taps.
    def inject_rows(rows)
      raise 'unconsumed draft features' if @pending_injection
      raise ArgumentError, 'invalid feature rows' unless rows.size.between?(1,8)
      raise 'batched draft injection needs resident feature taps' unless @buffers
      regions = rows.map(&:first)
      raise ArgumentError, 'rows need distinct regions' unless regions.uniq.size == regions.size
      store_live
      rows.each do |region,pos|
        raise ArgumentError, "invalid region #{region}" unless region.between?(0,@slots-1)
        _,next_pos = @regions[region]
        raise 'nonconsecutive draft features' if next_pos && pos != next_pos
      end
      positions = rows.map(&:last)
      rings = regions.map { |r| r*RING_WORDS }
      params = [0,rows.size,0,0,0,1,0,0] + positions.fill(0,rows.size...8) + rings.fill(0,rows.size...8) + [0]*8
      @host[@inject_params*4,INJECT_WORDS*4] = params.pack('L*')
      Compute.check(Compute.run_chain(@chain,1,2,true))
      rows.each do |region,pos|
        state = @regions[region]
        state[0] ||= pos
        state[1] = pos+1
      end
      load_live
    end

    # Feed count rows of one batch speculation pass (Qwen4Verifier#
    # verify_segments) to the drafter of the sequence in region: the target
    # feature rows from source_row on, at positions pos... Runs at once,
    # before the next target pass overwrites the feature taps.
    def inject_segment(region, pos, count, source_row) = inject_segments([[region,pos,count,source_row]])

    # #inject_segment for several sequences in one submission: segments is
    # [[region, pos, count, source_row], ...] with distinct regions and at
    # most eight rows in all.
    def inject_segments(segments)
      raise 'unconsumed draft features' if @pending_injection
      raise 'batched draft injection needs resident feature taps' unless @buffers
      regions = segments.map(&:first)
      raise ArgumentError, 'segments need distinct regions' unless regions.uniq.size == regions.size
      rows = segments.flat_map do |region,pos,count,source|
        raise ArgumentError, 'invalid feature rows' unless count.between?(1,8) && source >= 0
        raise ArgumentError, "invalid region #{region}" unless region.between?(0,@slots-1)
        count.times.map { |i| [pos+i,region*RING_WORDS,source+i] }
      end
      raise ArgumentError, 'invalid feature rows' unless rows.size.between?(1,8)
      store_live
      segments.each do |region,pos,_,_|
        _,next_pos = @regions[region]
        raise 'nonconsecutive draft features' if next_pos && pos != next_pos
      end
      positions, rings, sources = rows.transpose.map { |column| column + [0]*(8-rows.size) }
      @host[@inject_params*4,INJECT_WORDS*4] = ([0,rows.size,0,0,0,2,0,0] + positions + rings + sources).pack('L*')
      Compute.check(Compute.run_chain(@chain,1,2,true))
      segments.each do |region,pos,count,_|
        state = @regions[region]
        state[0] ||= pos
        state[1] = pos+count
      end
      load_live
    end

    # Exchange the live sequence's ring (region 0) with region other's, in VRAM.
    def swap_slot(other)
      return if other.zero?
      raise ArgumentError, "invalid region #{other}" unless other.between?(1,@slots-1)
      flush_injection
      triples = @kv.flatten.map { |base| [base*4,(base+other*RING_WORDS)*4,2048*128*4] }
      Compute.swap_regions(@ctx,triples.flatten.pack('Q*'),triples.size,@swap_scratch*4,2048*128*4)
      store_live
      @regions[0],@regions[other] = @regions[other],@regions[0]
      load_live
    end

    def flush_injection
      return unless @pending_injection
      Compute.check(Compute.run_chain(@chain,1,@pending_injection,true))
      @pending_injection = nil
    end

    def state_bytes = @state_ranges.sum { |_,words| words*4 }

    def snapshot
      flush_injection
      Compute.check(Compute.run_chain(@chain,1,Compute::SAVE_STATE))
      [@first,@next_pos,Compute.read_state(@host,@state_ranges)]
    end

    def rewind(snapshot)
      @first,@next_pos,data = snapshot
      @pending_injection = nil
      return unless data
      Compute.write_state(@host,@state_ranges,data)
      Compute.check(Compute.run_chain(@chain,1,Compute::LOAD_STATE))
    end

    def lattice(pos,anchor)
      raise 'missing committed features' unless pos==@next_pos
      @host[@params*4,32] = [pos,@width,@first,anchor,0,0,0,0].pack('L8')
      write_inputs([anchor])
      if @pending_injection
        Compute.check(Compute.run_draft(@ctx,@pending_injection))
        @pending_injection = nil
      else
        Compute.check(Compute.run_chain(@chain,1,0,true))
      end
      report_times
      @host[@result*4,(@width-1)*1088]
    end

    # Forecast several sequences in one pass over the drafter's weights:
    # segments is [[region, pos, anchor], ...] with distinct regions, each
    # drafted from its own region's ring as #lattice drafts the live one,
    # with rows rows (the anchor, then rows-1 masks). Attention and the
    # convolutions are causal, so a segment's rows match the first rows of
    # a full-width #lattice. segments*rows must fit the forecast width.
    # Returns each segment's lattice of rows-1 proposal rows.
    def lattice_segments(segments, rows)
      raise ArgumentError, 'invalid segment rows' unless rows.between?(2,@width) && segments.size.between?(1,@width/rows)
      regions = segments.map(&:first)
      raise ArgumentError, 'segments need distinct regions' unless regions.uniq.size == regions.size
      flush_injection
      store_live
      entries = segments.map do |region,pos,anchor|
        raise ArgumentError, "invalid region #{region}" unless region.between?(0,@slots-1)
        first,next_pos = @regions[region]
        raise 'missing committed features' unless next_pos && pos == next_pos
        [pos,first,region*RING_WORDS,anchor]
      end
      # Rows past the last segment read the first segment's ring; they write
      # no keys (word 1 bounds the provisional rows) and nobody reads them.
      positions, firsts, rings, anchors = (entries + [entries.first]*(8-entries.size)).transpose
      params = [positions[0],segments.size*rows,firsts[0],anchors[0],rows,0,0,0] + positions + firsts + rings + anchors
      @host[@params*4,PARAM_WORDS*4] = params.pack('L*')
      write_inputs(Array.new(@width) { |r| r%rows == 0 && r/rows < segments.size ? anchors[r/rows] : nil })
      Compute.check(Compute.run_chain(@chain,1,0,true))
      report_times
      raw = @host[@result*4,(@width-1)*1088]
      segments.each_index.map { |s| raw.byteslice(s*rows*1088,(rows-1)*1088) }
    end

    private

    # Forecast inputs: row r embeds anchors[r], or the mask token where that
    # is nil or missing.
    def write_inputs(anchors)
      @width.times do |r|
        if (anchor = anchors[r])
          @embedding.gather([anchor]) { |bytes| @host.pointer((@input+r*2048)*4,bytes) }
        else
          @host[(@input+r*2048)*4,8192] = @mask_row
        end
      end
    end

    def report_times
      return unless @gpu_times
      count = Compute.last_times(@ctx,@gpu_times,@forecast_labels.size)
      raise 'draft timestamp count mismatch' unless count==@forecast_labels.size
      @forecast_labels.zip(@gpu_times.unpack('d*')).group_by(&:first).each do |name,rows|
        warn "draft GPU %s %.3f ms" % [name,rows.sum(&:last)]
      end
      @gpu_times = nil
    end

    def store_live = @regions[0] = [@first,@next_pos]
    def load_live = (@first,@next_pos = @regions[0])

    # Prepared drafts may carry a custom head. Share a prepared head only
    # when its packed weights match the selected target byte for byte.
    def matching_head?(target)
      other = target.tensors.fetch('output.weight')
      return false unless @head.dims==other.dims && @head.type==other.type
      bytes = Weights.row_size(@head)*@head.dims.last
      File.open(@model.path,'rb') do |draft_io|
        File.open(target.path,'rb') do |target_io|
          draft_io.seek(@head.offset)
          target_io.seek(other.offset)
          a,b = +'',+''
          (0...bytes).step(4*1024**2).all? do |offset|
            size = [4*1024**2,bytes-offset].min
            Weights.read_exact(draft_io,size,a)==Weights.read_exact(target_io,size,b)
          end
        end
      end
    end

    # These dimensions also determine shader strides and workgroup counts.
    def validate_weights
      check = lambda do |name,dims,formats|
        t = case name
            when 'token_embd.weight' then @embedding_model.tensors.fetch(name)
            when 'output.weight' then @head
            else @model.tensors.fetch(name)
            end
        raise "unsupported draft tensor #{name}: #{t.dims} #{t.type}" unless t.dims==dims && formats.include?(t.type)
      end
      core = %w[Q8_0]
      check.call('token_embd.weight',[2048,@vocab],%w[BF16 Q5_K Q6_K Q8_0 F16 F32])
      check.call('fc.weight',[10240,2048],core)
      check.call('output.weight',[2048,@vocab],MATRIX_FORMAT.keys)
      %w[enc.output_norm output_norm].each { |name| check.call(name+'.weight',[2048],%w[F32]) }
      check.call('selector_hidden.weight',[2048,256],MATRIX_FORMAT.keys)
      %w[predecessor successor].each { |side| check.call("selector_#{side}.weight",[256,@vocab],%w[BF16]) }
      5.times do |i|
        b = "blk.#{i}."
        %w[attn ffn].each do |part|
          check.call(b+part+'_norm.weight',[2048],%w[F32])
          check.call(b+part+'_conv_base',[2048,2,2],%w[F32])
          check.call(b+part+'_conv_proj.weight',[2048,512],core)
        end
        %w[q k].each { |part| check.call(b+"attn_#{part}_norm.weight",[128],%w[F32]) }
        %w[q output].each { |part| check.call(b+"attn_#{part}.weight",[2048,2048],core) }
        %w[k v].each { |part| check.call(b+"attn_#{part}.weight",[2048,256],core) }
        %w[up gate].each { |part| check.call(b+"ffn_#{part}.weight",[2048,6144],core) }
        check.call(b+'ffn_down.weight',[6144,2048],core)
      end
    end

    def reserve(words)
      offset=(@words+15)&~15
      @words=offset+words
      offset
    end

    def kernel(name,formats=nil)
      @kernels[[name,formats]] ||= begin
        code=File.binread(File.expand_path("../../build/#{name}.spv",__dir__))
        status=formats ? Compute.add_wave32_variant(@ctx,code,code.bytesize,2,formats.pack('L2')) :
                         Compute.add_kernel(@ctx,code,code.bytesize)
        Compute.check(status)
        @kernels.size+1
      end
    end

    # joined: whether the next step waits for this one.
    def dispatch(pipe,grid,*args,joined:true)
      @profile_labels << @stage if @profile_labels
      x,y,z=grid
      Compute.public_send(joined ? :record_grid : :record_grid_unjoined,@ctx,pipe,args.pack('L*').ljust(64,"\0"),x,y||1,z||1)
    end

    def matrix(name,input,out,batch,gate:nil,prepared:false,joined:true)
      head = name=='output.weight'
      t=head ? @head : @model.tensors.fetch(name)
      cols,rows=t.dims
      format=MATRIX_FORMAT.fetch(t.type)
      second_format = gate ? MATRIX_FORMAT.fetch(@model.tensors.fetch(gate).type) : 0
      if !prepared && (format>=32 || second_format>=32)
        dispatch(kernel('prepare'),[cols*batch/32],input,0,0,0,0,@qx,0,0,0)
      end
      tile=[batch,8].min
      shader=tile==8 ? 'tile_prompt' : "qwen4_verify#{tile}"
      shader="dflash2_head#{tile}" if head && @shared_head
      weights = head && @shared_head ? @buffers.last.last : @weights.fetch(name)
      pipe=kernel(shader,[format,second_format])
      dispatch(pipe,[rows/4,batch/tile],input,@qx,out,cols,weights,gate ? @weights.fetch(gate) : 0,0,0,0,rows,joined:joined)
    end

    def norm(x,out,weight,batch)
      dispatch(0,[1,batch],0,x,out,2048,@weights.fetch(weight),1)
    end

    # Keys and values of the input that is quantized in @qx, and their place in
    # the ring: two steps, each independent of other layers' and of queries.
    def project_kv(layer,batch,input,joined:false)
      block="blk.#{layer}."
      matrix(block+'attn_k.weight',input,@k[layer],batch,prepared:true,joined:false)
      matrix(block+'attn_v.weight',input,@v[layer],batch,prepared:true,joined:joined)
    end

    def store_kv(layer,batch,mode,joined:false)
      keys,values=@kv[layer]
      dispatch(0,[2,batch],0,@k[layer],keys,128,@weights.fetch("blk.#{layer}.attn_k_norm.weight"),2,mode==1 ? @inject_params : @params,mode,values,@v[layer],joined:joined)
    end

    def record_injection(n)
      Compute.input(@ctx,@inject_params*4,INJECT_WORDS*4)
      if @buffers
        dispatch(kernel('dflash2_features'),[16,n,5],@inject_params,@features,*@buffers.first(5).map(&:last))
      else
        Compute.input(@ctx,@features*4,n*40960)
      end
      matrix('fc.weight',@features,@hidden,n)
      norm(@hidden,@norm,'enc.output_norm.weight',n)
      dispatch(kernel('prepare'),[2048*n/32],@norm,0,0,0,0,@qx,0,0,0)
      5.times { |i| project_kv(i,n,@norm,joined:i==4) }
      5.times { |i| store_kv(i,n,1,joined:i==4) }
    end

    def convolution(prefix,x,out,side,residual=0)
      dispatch(0,[16,@width],1,x,out,@dynamic,@weights.fetch(prefix+'_conv_base'),side,residual,@params)
    end

    def record_forecast
      n=@width
      Compute.input(@ctx,@params*4,PARAM_WORDS*4)
      Compute.input(@ctx,@input*4,n*8192)
      residual=@input
      5.times do |i|
        @stage="layer #{i}"
        b="blk.#{i}."
        norm(residual,@norm,b+'attn_norm.weight',n)
        matrix(b+'attn_conv_proj.weight',@norm,@dynamic,n)
        convolution(b+'attn',@norm,@convolved,0)
        dispatch(kernel('prepare'),[2048*n/32],@convolved,0,0,0,0,@qx,0,0,0)
        project_kv(i,n,@convolved)
        matrix(b+'attn_q.weight',@convolved,@proj,n,prepared:true)
        store_kv(i,n,2)
        dispatch(0,[16,n],0,@proj,@q,128,@weights.fetch(b+'attn_q_norm.weight'),16,@params,0)
        dispatch(0,[64,n,16],2,@q,@tiles,*@kv[i],@params)
        dispatch(0,[16,n],3,@tiles,@convolved)
        matrix(b+'attn_output.weight',@convolved,@proj,n)
        convolution(b+'attn',@proj,@hidden,1,residual)
        norm(@hidden,@norm,b+'ffn_norm.weight',n)
        matrix(b+'ffn_conv_proj.weight',@norm,@dynamic,n)
        convolution(b+'ffn',@norm,@convolved,0)
        matrix(b+'ffn_gate.weight',@convolved,@ff,n,gate:b+'ffn_up.weight')
        matrix(b+'ffn_down.weight',@ff,@proj,n)
        convolution(b+'ffn',@proj,@hidden,1,@hidden)
        residual=@hidden
      end
      @stage='output norm and selector gate'
      norm(residual,@norm,'output_norm.weight',n)
      matrix('selector_hidden.weight',@norm,@gate,n)
      @stage='vocabulary projection'
      matrix('output.weight',@norm,@logits,n)
      @stage='candidate selection'
      input=@logits+@vocab # The anchor has no proposal distribution.
      count=@vocab
      i=0
      loop do
        groups=(count+255)/256
        out=@lists[i%2]
        dispatch(kernel('dflash2_top16'),[groups,n-1],input,out,count,i.zero? ? 0 : 1)
        input=out
        break if groups==1
        count=groups*16
        i+=1
      end
      dispatch(0,[256,n-1],4,input,@result,@table_word,@table_word+@vocab*128,@gate,@params)
      Compute.output(@ctx,@result*4,(n-1)*1088)
    end
  end
end
