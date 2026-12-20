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
      def initialize(model, spec, layers, capacity, logits: false, greedy: false)
        raise ArgumentError, "context size must be between 1 and #{spec.context}" unless capacity.between?(1, spec.context)
        @spec = spec
        @post_eps = bits(POST_NORM_EPS)
        super(model, layers, capacity, logits: logits, greedy: greedy)
      end

      def input_width = @spec.width
      def extra_inputs = []

      private

      def meta(key) = @model.metadata.fetch("#{ARCH}.#{key}")
      def decode_shader = 'decode_muse'
      def attention_shader = 'attention_window'
      def tile_formats = Qwen4::TILES
      def variant_loader(shader) = shader == 'tile_matvec' ? :add_wave32_variant : super

      def weight_row_bytes(t, expand)
        raise "unsupported weight format #{t.type} in #{t.name}" if expand
        Weights.row_size(t)
      end

      def upload_extra_parameters(arena)
        arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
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
        tiles = (@capacity + 15) / 16
        partial = reserve(heads * tiles * (dim + 2))
        out = alloc(dim * heads)
        record(1, [tiles, heads], q, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, 0, window)
        if tiles >= 64
          record(0, heads * (dim/16), 13, partial, qg, out, dim, @position, tiles)
        else
          record(0, heads, 7, partial, qg, out, dim, @position, tiles)
        end
        matrix('attn_output', out)
      end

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
    def self.graphs(model, spec, capacity, greedy: false)
      groups = (0...spec.layers).each_slice(GROUP).map { |layers| Decoder.new(model, spec, layers, capacity) }
      groups << Decoder.new(model, spec, [], capacity, logits: true, greedy: greedy)
    end
  end
end
