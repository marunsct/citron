require_relative 'draft_graph'

module Citron
  # Compares a drafter's GGUF with what DraftGraph loads, item by item, so
  # that a file that will not do names every reason and not just the first.
  # Reads metadata and the tensor table only.
  class DraftCheck
    Item = Struct.new(:name, :found, :expected, :ok)

    HPARAMS = {
      'block_count' => 5, 'block_size' => 8, 'embedding_length' => 2048, 'feed_forward_length' => 6144, 'attention.head_count' => 16,
      'attention.head_count_kv' => 2, 'attention.sliding_window' => 2048, 'attention.sliding_window_pattern' => [1]*5, 'attention.causal' => 1,
      'conv_kernel_size' => 2, 'conv_group_size' => 16, 'selector_rank' => 256, 'selector_top_k' => 16, 'rope.freq_base' => 1e7,
      'target_feature' => 'hc_mixed', 'attention.key_length' => 128, 'attention.value_length' => 128, 'rope.dimension_count' => 128
    }.freeze
    HEAD = DraftGraph::MATRIX_FORMAT.keys
    # A file may leave these to the target model.
    SHARED = %w[token_embd.weight output.weight].freeze

    # Dimensions and formats of every tensor, for a vocabulary of that size.
    def self.tensors(vocab)
      table = {
        'token_embd.weight' => [[2048, vocab], %w[BF16 Q5_K Q6_K Q8_0 F16 F32]], 'output.weight' => [[2048, vocab], HEAD],
        'fc.weight' => [[10240, 2048], %w[Q8_0]], 'enc.output_norm.weight' => [[2048], %w[F32]], 'output_norm.weight' => [[2048], %w[F32]],
        'selector_hidden.weight' => [[2048, 256], HEAD], 'selector_predecessor.weight' => [[256, vocab], %w[BF16]],
        'selector_successor.weight' => [[256, vocab], %w[BF16]]
      }
      5.times do |i|
        block = {
          'attn_norm.weight' => [[2048], %w[F32]], 'attn_conv_base' => [[2048, 2, 2], %w[F32]], 'attn_conv_proj.weight' => [[2048, 512], %w[Q8_0]],
          'attn_q.weight' => [[2048, 2048], %w[Q8_0]], 'attn_k.weight' => [[2048, 256], %w[Q8_0]], 'attn_v.weight' => [[2048, 256], %w[Q8_0]],
          'attn_output.weight' => [[2048, 2048], %w[Q8_0]], 'attn_q_norm.weight' => [[128], %w[F32]], 'attn_k_norm.weight' => [[128], %w[F32]],
          'ffn_norm.weight' => [[2048], %w[F32]], 'ffn_conv_base' => [[2048, 2, 2], %w[F32]], 'ffn_conv_proj.weight' => [[2048, 512], %w[Q8_0]],
          'ffn_up.weight' => [[2048, 6144], %w[Q8_0]], 'ffn_gate.weight' => [[2048, 6144], %w[Q8_0]], 'ffn_down.weight' => [[6144, 2048], %w[Q8_0]]
        }
        block.each { |name, wanted| table["blk.#{i}.#{name}"] = wanted }
      end
      table
    end

    attr_reader :items

    # model: a GGUF.
    def initialize(model)
      @items = []
      meta = model.metadata
      check('general.architecture', meta['general.architecture'], 'dflash')
      HPARAMS.each { |name, expected| check("dflash.#{name}", meta["dflash.#{name}"], expected) }
      eps = meta['dflash.attention.layer_norm_rms_epsilon']
      check('dflash.attention.layer_norm_rms_epsilon', eps, '1e-6', eps.is_a?(Numeric) && (eps-1e-6).abs < 1e-12)
      taps = meta['dflash.target_layers']
      check('dflash.target_layers', taps, 'five layers, ascending', taps.is_a?(Array) && taps.size == 5 && taps == taps.uniq.sort)
      list = meta['tokenizer.ggml.tokens']
      vocab = list[:array_length] if list.is_a?(Hash)
      check('tokenizer.ggml.tokens', vocab, '16 to 262140, a multiple of 4', !!vocab&.then { |n| n.between?(16, 262_140) && (n % 4).zero? })
      mask = meta['tokenizer.ggml.mask_token_id']
      check('tokenizer.ggml.mask_token_id', mask, 'an id of the vocabulary', mask.is_a?(Integer) && !!vocab && mask.between?(0, vocab-1))
      DraftCheck.tensors(vocab).each do |name, (dims, formats)|
        tensor = model.tensors[name]
        next check(name, nil, 'taken from the target', true) if tensor.nil? && SHARED.include?(name)
        check(name, tensor && "#{tensor.type} #{tensor.dims.join(' x ')}", "#{formats.join('|')} #{dims.join(' x ')}",
              !!tensor && tensor.dims == dims && formats.include?(tensor.type))
      end
    end

    def ok? = @items.all?(&:ok)
    def problems = @items.reject(&:ok)

    private

    def check(name, found, expected, ok = found == expected) = @items << Item.new(name, found, expected, ok)
  end
end
