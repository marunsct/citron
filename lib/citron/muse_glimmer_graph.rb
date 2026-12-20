require_relative 'graph'
require_relative 'qwen4'
require_relative 'muse_glimmer'

module Citron
  module MuseGlimmer
    # Single-sequence Muse Glimmer decode, one token per step. Each instance
    # records a consecutive group of layers; the group with logits: true
    # holds the output head. Every layer keeps a full-length Q8 K/V cache;
    # the sliding layers attend only to the last `window` positions of it.
    #
    # Per layer (reference: transformers' MuseGlimmerTextDecoderLayer):
    #   h = attn_norm(x)
    #   x = x + post_attention_norm(o_proj(attention(h) * sigmoid(gate(h))))
    #   x = x + post_ffw_norm(down(silu(gate(ffn_norm(x))) * up(ffn_norm(x))))
    # with a weightless RMS norm on the embedding before layer 0, and
    # logits = cap * tanh(scale * output(output_norm(x)) / cap) at the end.
    class Decoder < Graph
      # batch > 1 also records a prompt schedule that runs `batch` prompt
      # tokens per step (Graph#build_prompt_schedule); decode still runs one.
      def initialize(model, spec, layers, capacity, logits: false, greedy: false, batch: 1)
        raise ArgumentError, "context size must be between 1 and #{spec.context}" unless capacity.between?(1, spec.context)
        raise ArgumentError, "Muse prefill batches are 1 through 32 or #{MATRIX_BATCHES.join(', ')}" unless batch.between?(1, 32) || MATRIX_BATCHES.include?(batch)
        @spec = spec
        @post_eps = bits(POST_NORM_EPS)
        @batch_width = batch
        super(model, layers, capacity, logits: logits, greedy: greedy, batch: batch)
      end

      def input_width = @spec.width

      # Narrower prompt schedules for a prompt's remainder, as [width, run
      # mode] pairs: a 7,984-token prompt at batch 512 runs 15 x 512, then
      # 256 + 32 + 8 rows and 7 single steps instead of 303 single steps.
      def tail_modes
        return [] unless MATRIX_BATCHES.include?(@batch_width)
        TAIL_WIDTHS.select { |width| width < @batch_width }.each_with_index.map { |width, i| [width, i + 2] }
      end
      def extra_inputs = []

      private

      def meta(key) = @model.metadata.fetch("#{ARCH}.#{key}")
      def decode_shader = 'decode_muse'
      def attention_shader = 'attention_window'
      def tile_formats = Qwen4::TILES
      def variant_loader(shader) = %w[tile_matvec qwen4_backbone_wmma].include?(shader) ? :add_wave32_variant : super

      def matrix_projection?(formats, args)
        (@batch % 128).zero? && formats.all? { |f| f.zero? || MATRIX_FORMATS.include?(f) } &&
          (args[3] % 64).zero? && (args[9] % 128).zero?
      end

      # A matrix dispatch over all prompt rows: tiles of 128 output rows by
      # 128 tokens.
      def matrix_dispatch(format, args)
        @prompt_dispatches << [prompt_kernel('qwen4_backbone_wmma', [format, 0]), args.pack('L16'), args[9]/128, @batch/128]
      end

      def schedule_projection(kernel, groups, args)
        first, second = @variants.key(kernel)
        return super unless !groups.is_a?(Array) && matrix_projection?([first, second], args)
        return matrix_dispatch(first, args) if second.zero?
        # The fused SwiGLU projection: gate and up separately, then
        # silu(gate) * up (decode op 3) over every row at once.
        raise 'a fused projection with a residual needs its own op' unless args[6].zero?
        rows = args[9]
        raise 'SwiGLU scratch is sized for the FFN width' unless @swiglu && rows == @spec.ffn
        gate, up = @swiglu
        matrix_dispatch(first, args.dup.tap { |a| a[2], a[5], a[6] = gate, 0, 0 })
        matrix_dispatch(second, args.dup.tap { |a| a[2], a[4], a[5], a[6] = up, args[5], 0, 0 })
        size = @batch * rows
        @strides[gate] = @strides[up] = size
        prompt_op(0, (size + 63) / 64, [3, gate, up, args[2], size] + [0]*11, 0, 1)
      end

      # From 128 prompt rows, projections run on the cooperative-matrix
      # kernel that Qwen4's backbone uses (qwen4_backbone_wmma).
      MATRIX_BATCHES = [128, 256, 512].freeze
      MATRIX_FORMATS = Qwen4::BACKBONE_MATRIX_FORMATS

      PROMPT_SHADERS = { 0 => 'decode_muse_prompt', 1 => 'attention_window_prompt' }.freeze
      def prompt_shader(kernel) = PROMPT_SHADERS.fetch(kernel) { super }
      # Prompt operands that differ per token: elementwise sums (op 4) and
      # the logit cap (op 10) on top of the generic ones.
      MUSE_TOKEN_ARGS = { 4 => [1,2,3], 10 => [1,3] }.freeze
      def token_fields(op) = MUSE_TOKEN_ARGS.fetch(op) { super }
      # The SwiGLU scratch of matrix prefill. It is reserved here, before
      # the prompt parameters, which start at the arena's end when the
      # schedule is built: a reserve during scheduling would overlap them.
      # Tail schedules run first at their own width, so the scratch is
      # sized once, for the full batch.
      def prepare_prompt_workspace
        return unless MATRIX_BATCHES.include?(@batch_width)
        @swiglu ||= [reserve(@batch_width*@spec.ffn), reserve(@batch_width*@spec.ffn)]
      end

      TAIL_WIDTHS = [256, 128, 32, 16, 8].freeze

      def build_prompt_schedule
        super
        full = [@batch, @prompt_base, @prompt_params, @prompt_dispatches]
        @tails = {}
        begin
          tail_modes.each do |width, mode|
            @batch = width
            super
            @tails[mode] = [width, @prompt_base, @prompt_params, @prompt_dispatches]
          end
        ensure
          @batch, @prompt_base, @prompt_params, @prompt_dispatches = full
        end
      end

      def relocate_extra_schedules(resolve)
        @tails&.each_value do |schedule|
          schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
          schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
        end
      end

      def record_extra_schedules(ctx, previous, readback)
        @tails&.each do |mode, (width, _, _, dispatches)|
          Compute.check(Compute.begin_extra(ctx, mode - 2))
          record_prompt_rows(ctx, previous, width, dispatches)
          Compute.output(ctx, @output*4, width*@output_size*4) if readback
          Compute.check(Compute.finish(ctx))
        end
      end
      def relocate_extra_inputs(_resolve); end

      def weight_row_bytes(t, expand)
        raise "unsupported weight format #{t.type} in #{t.name}" if expand
        Weights.row_size(t)
      end

      def upload_extra_parameters(arena)
        arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
        @tails&.each_value { |_, base, params, _| arena[base*4, params.bytesize] = params }
      end

      def norm(x, name, dim, heads = 1, eps: @eps)
        out = alloc(dim * heads)
        record(0, heads, 0, x, weight(name + '.weight').first, out, dim, eps)
        out
      end

      def build_layer(x, layer)
        @layer = layer
        x = embedding_norm(x) if layer.zero?
        attended = norm(attention(norm(x, 'attn_norm', @emb)), 'post_attention_norm', @emb, eps: @post_eps)
        x = elementwise(4, x, attended, @emb)
        h = norm(x, 'ffn_norm', @emb)
        hidden = fused_projection(h, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
        ffn = norm(matrix('ffn_down', hidden), 'post_ffw_norm', @emb, eps: @post_eps)
        elementwise(4, x, ffn, @emb)
      end

      # The embedding table has no norm weight; normalize with ones.
      def embedding_norm(x)
        @ones ||= reserve(@emb)
        out = alloc(@emb)
        record(0, 1, 0, x, @ones, out, @emb, @eps)
        out
      end

      def attention(x)
        dim, heads, kvheads = @spec.head_dim, @spec.heads, @spec.kv_heads
        qg = matrix('attn_qg', x)
        k = matrix('attn_kr', x)
        v = matrix('attn_v', x)
        rotary, base = @spec.rotary_dims(@layer), bits(@spec.rope_base)
        q = alloc(dim * heads)
        record(0, heads, 5, qg, weight('attn_q_norm.weight').first, q, 2*dim, dim, rotary, @position, @eps, base)
        key = alloc(dim * kvheads)
        record(0, kvheads, 5, k, weight('attn_k_norm.weight').first, key, dim, dim, rotary, @position, @eps, base)
        blocks = kvheads * dim / 32
        kc, vc = [key, v].map { |vec| write_attention_cache(vec, blocks, dim) }
        window = @spec.sliding?(@layer) ? @spec.window : 0
        # A sliding layer's tiles start at its window (attention_window.spv).
        tiles = (@capacity + 15) / 16
        tiles = [tiles, window / 16 + 1].min if window.positive?
        # As in Graph#attention: prompt rows reuse the partials in groups.
        stride = heads * tiles * (dim + 2)
        slots = (32 * 1024**2 / (stride * 4)).clamp(1, @batch)
        partial = attention_workspace(stride, slots)
        @strides[partial] = stride
        @partial_slots[partial] = slots
        matrix_attention(partial, dim, heads, kvheads) if @batch >= 16 && (@batch % 16).zero?
        out = alloc(dim * heads)
        record(1, [tiles, heads], q, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, 0, window)
        if tiles >= 64
          record(0, heads * (dim/16), 13, partial, qg, out, dim, @position, tiles)
        else
          record(0, heads, 7, partial, qg, out, dim, @position, tiles)
        end
        matrix('attn_output', out)
      end

      # Prompt rows from 16 on run attention on cooperative-matrix tiles of
      # 16 queries by 128 keys (prompt_attention_muse.spv), with Graph's
      # staging and merge ops. Every layer of a graph runs its attention in
      # turn, so they share one set of partials and staged keys and values.
      def matrix_attention(partial, dim, heads, kvheads)
        splits = (@capacity + 127) / 128
        window = [32, splits].min
        stride = heads * window * (dim + 2)
        lanes = [64, @batch].min
        @matrix_scratch ||= begin
          dest = reserve(stride * lanes)
          @strides[dest] = stride
          @partial_slots[dest] = lanes
          @words = (@words + 15) & ~15
          cache_words = window * 128 * kvheads * dim / 2
          [dest, reserve(cache_words), reserve(cache_words)]
        end
        dest, keys, values = @matrix_scratch
        merged = alloc(heads * ((splits + window - 1) / window) * (dim + 2)) if window < splits
        @matrix_partials[partial] = [dest, splits, window, keys, values, merged]
      end

      def matrix_attention_shader = 'prompt_attention_muse'
      # The window of a sliding layer (0 for a global one), from its tile op.
      def matrix_attention_extra(args) = [args[10]]

      def head_input(x) = norm(x, 'output_norm', @emb)

      def output_projection(x)
        logits = matrix('output', x)
        capped = alloc(@output_size)
        record(0, (@output_size + 63) / 64, 10, logits, 0, capped, @output_size, bits(@spec.logit_scale), bits(@spec.softcap))
        capped
      end
    end

    # Layer groups of at most GROUP layers, then the head.
    GROUP = 8
    def self.graphs(model, spec, capacity, greedy: false, batch: 1)
      groups = (0...spec.layers).each_slice(GROUP).map { |layers| Decoder.new(model, spec, layers, capacity, batch: batch) }
      groups << Decoder.new(model, spec, [], capacity, logits: true, greedy: greedy)
    end
  end
end
