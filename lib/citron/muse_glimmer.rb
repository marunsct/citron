require_relative 'gguf'
require_relative 'weights'

module Citron
  # Meta's Muse Glimmer 30B (1.0 and 1.5) text model, in the GGUF layout that
  # llama.cpp's converter writes (architecture "muse-glimmer"):
  #
  # - The norm weights already include the reference model's "1 + w".
  # - attn_q_norm holds qk_scale_factor (3.87) and attn_k_norm holds ones, so
  #   the weightless QK norm becomes an ordinary weighted RMS norm.
  # - Q and K rows are stored in ggml's interleaved ("NORM") RoPE order.
  # - The attention output gate is its own tensor, attn_gate.
  #
  # Citron's RoPE pairs channel i with i + head_dim/2 (NEOX order), and its
  # gated attention merge reads each head's query and gate side by side. The
  # layout installed here gives the graph both without touching a kernel: it
  # adds virtual tensors whose rows are the file's rows in another order.
  module MuseGlimmer
    ARCH = 'muse-glimmer'.freeze

    # llama.cpp hard-codes the post-attention and post-FFN norm epsilon too.
    POST_NORM_EPS = 1e-8

    # Matrix formats that Citron's tile kernels read today.
    MATRIX_TYPES = %w[Q8_0 Q4_K Q5_K Q6_K Q3_K Q2_K IQ4_XS IQ3_XXS IQ3_S IQ2_XXS IQ2_XS IQ2_S IQ1_S IQ1_M].freeze
    # Embedding rows are gathered on the host, so any ggml type works there.
    NORM_TYPES = %w[F32].freeze

    LAYER_MATRICES = %w[attn_q attn_k attn_v attn_gate attn_output ffn_gate ffn_up ffn_down].freeze
    LAYER_NORMS = %w[attn_norm post_attention_norm ffn_norm post_ffw_norm attn_q_norm attn_k_norm].freeze

    def self.model?(model) = model.metadata['general.architecture'] == ARCH

    # Rows of a [heads*head_dim] Q or K projection, listed in NEOX order: the
    # row that ends up at channel s*half + i of head h is the file's row
    # h*head_dim + 2i + s.
    def self.neox_rows(heads, head_dim)
      raise ArgumentError, 'head width must be even' unless head_dim.even?
      half = head_dim / 2
      (0...heads).flat_map do |h|
        (0...head_dim).map do |r|
          s, i = r.divmod(half)
          h*head_dim + 2*i + s
        end
      end
    end

    # A matrix assembled from whole rows of tensors in the file. Graph#weight
    # treats it like a GGUF tensor; source_io gives Weights.load the rows in
    # this order.
    class VirtualTensor
      attr_reader :name, :dims, :type, :row_offsets

      def initialize(name, sources)
        types = sources.map { |t,_| t.type }.uniq
        cols = sources.map { |t,_| t.dims.first }.uniq
        raise ArgumentError, "#{name}: sources mix types #{types.join(', ')}" unless types.size == 1
        raise ArgumentError, "#{name}: sources mix widths #{cols.join(', ')}" unless cols.size == 1
        @name, @type = name, types.first
        stride = Weights.row_size(sources.first.first)
        @row_offsets = sources.flat_map do |t,rows|
          raise ArgumentError, "#{name}: #{t.name} is not a matrix" unless t.dims.size == 2
          rows.map do |r|
            raise RangeError, "#{name}: row #{r} outside #{t.name}" unless r.between?(0, t.dims[1]-1)
            t.offset + r*stride
          end
        end
        @dims = [cols.first, @row_offsets.size]
      end

      # Weights.load seeks to the tensor's offset first.
      def offset = 0

      def source_io(io) = RowSource.new(io, @row_offsets, Weights.row_size(self))
    end

    # Reads a VirtualTensor's rows from the model file as if they were stored
    # contiguously. Runs of consecutive source rows are read in one call.
    class RowSource
      def initialize(io, row_offsets, stride)
        @io, @rows, @stride, @pos = io, row_offsets, stride, 0
      end

      def seek(pos)
        @pos = pos
        0
      end

      def read(size, buffer = nil)
        unless (@pos % @stride).zero? && (size % @stride).zero?
          raise ArgumentError, 'virtual tensors are read in whole rows'
        end
        first, count = @pos / @stride, size / @stride
        return nil if first + count > @rows.size
        data = String.new(capacity: size, encoding: Encoding::BINARY)
        r = first
        while r < first + count
          run = 1
          run += 1 while r + run < first + count && @rows[r+run] == @rows[r+run-1] + @stride
          @io.seek(@rows[r])
          chunk = @io.read(run * @stride)
          return nil unless chunk && chunk.bytesize == run * @stride
          data << chunk
          r += run
        end
        @pos += size
        buffer ? buffer.replace(data) : data
      end
    end

    # The model's shape, read from GGUF metadata and checked against its tensors.
    class Spec
      attr_reader :model, :layers, :width, :ffn, :heads, :kv_heads, :head_dim, :window, :rope_base,
                  :rope_dims, :context, :vocab, :eps, :logit_scale, :softcap, :sliding

      def initialize(model)
        raise ArgumentError, "expected a #{ARCH} checkpoint" unless MuseGlimmer.model?(model)
        @model = model
        @layers = meta('block_count')
        @width = meta('embedding_length')
        @ffn = meta('feed_forward_length')
        @heads = meta('attention.head_count')
        @kv_heads = meta('attention.head_count_kv')
        @head_dim = meta('attention.key_length', @width / @heads)
        value_dim = meta('attention.value_length', @head_dim)
        raise ArgumentError, 'key and value widths differ' unless value_dim == @head_dim
        @window = meta('attention.sliding_window')
        @rope_base = meta('rope.freq_base', 10_000.0)
        @rope_dims = meta('rope.dimension_count', @head_dim)
        @context = meta('context_length')
        @eps = meta('attention.layer_norm_rms_epsilon')
        @logit_scale = meta('logit_scale', 1.0)
        @softcap = meta('final_logit_softcapping', 0.0)
        @sliding = sliding_pattern
        @vocab = model.tensors.fetch('token_embd.weight') { raise ArgumentError, 'missing token_embd.weight' }.dims.last
        check_shape
      end

      # Every fourth layer (3, 7, ...) attends to the whole context without
      # RoPE; the others see the last `window` positions with RoPE.
      def global?(layer) = !@sliding.fetch(layer)
      def sliding?(layer) = @sliding.fetch(layer)
      def global_layers = (0...@layers).select { |l| global?(l) }
      def rotary_dims(layer) = sliding?(layer) ? @rope_dims : 0

      # Problems that keep Citron from running this file, one line each.
      def problems
        out = []
        expected_tensors.each do |name, dims, kinds|
          t = @model.tensors[name]
          next out << "missing #{name}" unless t
          out << "#{name} has shape #{t.dims.inspect}, expected #{dims.inspect}" unless t.dims == dims
          out << "#{name} has type #{t.type}, which Citron cannot read as a #{kinds == MATRIX_TYPES ? 'matrix' : 'norm'}" if kinds && !kinds.include?(t.type)
        end
        @layers.times do |l|
          q, gate = %w[attn_q attn_gate].map { |n| @model.tensors["blk.#{l}.#{n}.weight"] }
          next unless q && gate && q.type != gate.type
          out << "blk.#{l}: attn_q is #{q.type} but attn_gate is #{gate.type}; Citron fuses them into one matrix"
        end
        out << "head width #{@head_dim} is not a multiple of 32" unless (@head_dim % 32).zero?
        out << "RoPE covers #{@rope_dims} of #{@head_dim} channels" unless @rope_dims == @head_dim
        out
      end

      # Add the reordered projections the graph reads:
      #   blk.N.attn_qg.weight  per head, the query rows in NEOX order, then the gate rows
      #   blk.N.attn_kr.weight  the key rows in NEOX order
      def install_layout!
        q_rows = MuseGlimmer.neox_rows(@heads, @head_dim)
        k_rows = MuseGlimmer.neox_rows(@kv_heads, @head_dim)
        @layers.times do |l|
          q, gate, k = %w[attn_q attn_gate attn_k].map { |n| @model.tensors.fetch("blk.#{l}.#{n}.weight") }
          sources = (0...@heads).flat_map do |h|
            head = (h*@head_dim...(h+1)*@head_dim)
            [[q, q_rows[head]], [gate, head.to_a]]
          end
          add(VirtualTensor.new("blk.#{l}.attn_qg.weight", sources))
          add(VirtualTensor.new("blk.#{l}.attn_kr.weight", [[k, k_rows]]))
        end
        self
      end

      # Bytes of the matrices that stay on the GPU (the embedding table stays
      # on the host), and of the Q8 K/V cache per token for the global layers.
      def gpu_weight_bytes
        @model.tensors.each_value.sum do |t|
          next 0 if t.name == 'token_embd.weight'
          Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)
        end
      end

      def kv_bytes_per_token(layer_count = global_layers.size) = layer_count * 2 * (@kv_heads * @head_dim / 32) * 36

      def ring_bytes = (@layers - global_layers.size) * @window * kv_bytes_per_token(1)

      private

      def add(tensor) = @model.tensors[tensor.name] = tensor

      def meta(key, default = nil)
        full = "#{ARCH}.#{key}"
        return @model.metadata.fetch(full) if @model.metadata.key?(full)
        raise ArgumentError, "missing #{full}" if default.nil?
        default
      end

      # llama.cpp reads the pattern as one flag per layer (true = sliding) or,
      # failing that, a period whose last layer is global.
      def sliding_pattern
        pattern = @model.metadata["#{ARCH}.attention.sliding_window_pattern"]
        if pattern.is_a?(Array)
          raise ArgumentError, 'sliding window pattern does not match the layer count' unless pattern.size == @layers
          return pattern.map { |flag| flag != 0 && flag != false }
        end
        period = pattern.is_a?(Integer) ? pattern : 4
        (0...@layers).map { |l| l % period < period - 1 }
      end

      def check_shape
        raise ArgumentError, 'query heads must be a multiple of key/value heads' unless (@heads % @kv_heads).zero?
        raise ArgumentError, 'expected a positive sliding window' unless @window.positive?
        raise ArgumentError, 'expected at least one global attention layer' if global_layers.empty?
      end

      def expected_tensors
        q, kv = @heads*@head_dim, @kv_heads*@head_dim
        list = [['token_embd.weight', [@width, @vocab], nil], ['output_norm.weight', [@width], NORM_TYPES],
                ['output.weight', [@width, @vocab], MATRIX_TYPES]]
        @layers.times do |l|
          b = "blk.#{l}."
          list.concat([["#{b}attn_q.weight", [@width, q]], ["#{b}attn_k.weight", [@width, kv]],
                       ["#{b}attn_v.weight", [@width, kv]], ["#{b}attn_gate.weight", [@width, q]],
                       ["#{b}attn_output.weight", [q, @width]], ["#{b}ffn_gate.weight", [@width, @ffn]],
                       ["#{b}ffn_up.weight", [@width, @ffn]], ["#{b}ffn_down.weight", [@ffn, @width]]].map { |n,d| [n,d,MATRIX_TYPES] })
          %w[attn_norm post_attention_norm ffn_norm post_ffw_norm].each { |n| list << ["#{b}#{n}.weight", [@width], NORM_TYPES] }
          %w[attn_q_norm attn_k_norm].each { |n| list << ["#{b}#{n}.weight", [@head_dim], NORM_TYPES] }
        end
        list
      end
    end
  end
end
