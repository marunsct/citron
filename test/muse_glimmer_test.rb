require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/muse_glimmer'
require_relative '../lib/citron/generation'
require_relative '../lib/citron/muse_glimmer_graph'

class MuseGlimmerTest < Minitest::Test
  WIDTH, HEADS, KV_HEADS, HEAD_DIM, FFN, LAYERS, VOCAB, WINDOW = 256, 4, 2, 64, 512, 4, 32, 8
  Q8_ROW = WIDTH / 32 * 34

  # A small GGUF v3 file in the muse-glimmer layout. Every Q8_0 row is filled
  # with a byte pattern that names its tensor and row, so reordered reads can
  # be traced back to their source.
  def write_model(path, overrides = {}, pattern: [1, 1, 1, 0], gate_type: nil, matrix_type: 'Q8_0')
    meta = {
      'general.architecture' => [8, 'muse-glimmer'], 'general.alignment' => [4, 32],
      'muse-glimmer.block_count' => [4, LAYERS], 'muse-glimmer.context_length' => [4, 1_048_576],
      'muse-glimmer.embedding_length' => [4, WIDTH], 'muse-glimmer.feed_forward_length' => [4, FFN],
      'muse-glimmer.attention.head_count' => [4, HEADS], 'muse-glimmer.attention.head_count_kv' => [4, KV_HEADS],
      'muse-glimmer.attention.key_length' => [4, HEAD_DIM], 'muse-glimmer.attention.value_length' => [4, HEAD_DIM],
      'muse-glimmer.attention.sliding_window' => [4, WINDOW], 'muse-glimmer.rope.freq_base' => [6, 500_000.0],
      'muse-glimmer.attention.layer_norm_rms_epsilon' => [6, 1e-5], 'muse-glimmer.logit_scale' => [6, 0.19611613],
      'muse-glimmer.final_logit_softcapping' => [6, 20.0],
      'muse-glimmer.attention.sliding_window_pattern' => [9, pattern]
    }.merge(overrides)
    gate_type ||= matrix_type
    tensors = [['token_embd.weight', [WIDTH, VOCAB], 'Q8_0'], ['output_norm.weight', [WIDTH], 'F32'],
               ['output.weight', [WIDTH, VOCAB], 'Q8_0']]
    LAYERS.times do |l|
      b = "blk.#{l}."
      tensors.concat([["#{b}attn_q.weight", [WIDTH, HEADS*HEAD_DIM], matrix_type], ["#{b}attn_k.weight", [WIDTH, KV_HEADS*HEAD_DIM], matrix_type],
                      ["#{b}attn_v.weight", [WIDTH, KV_HEADS*HEAD_DIM], matrix_type], ["#{b}attn_gate.weight", [WIDTH, HEADS*HEAD_DIM], gate_type],
                      ["#{b}attn_output.weight", [HEADS*HEAD_DIM, WIDTH], matrix_type], ["#{b}ffn_gate.weight", [WIDTH, FFN], matrix_type],
                      ["#{b}ffn_up.weight", [WIDTH, FFN], matrix_type], ["#{b}ffn_down.weight", [FFN, WIDTH], matrix_type]])
      %w[attn_norm post_attention_norm ffn_norm post_ffw_norm].each { |n| tensors << ["#{b}#{n}.weight", [WIDTH], 'F32'] }
      %w[attn_q_norm attn_k_norm].each { |n| tensors << ["#{b}#{n}.weight", [HEAD_DIM], 'F32'] }
    end
    blobs = tensors.each_with_index.map do |(name, dims, type), id|
      rows = dims.drop(1).reduce(1, :*)
      if type == 'F32'
        [1.0].pack('e') * dims.first
      else
        stride = Citron::Weights.ggml_row_size(Citron::GGUF::TYPES.index(type), dims.first)
        (0...rows).map { |r| [id, r].pack('S<S<') * (stride / 4) + "\0" * (stride % 4) }.join
      end
    end
    File.open(path, 'wb') do |f|
      f.write('GGUF', [3, tensors.size, meta.size].pack('L<Q<Q<'))
      meta.each do |key, (type, value)|
        f.write([key.bytesize].pack('Q<'), key, [type].pack('L<'))
        case type
        when 4 then f.write([value].pack('L<'))
        when 6 then f.write([value].pack('e'))
        when 8 then f.write([value.bytesize].pack('Q<'), value)
        when 9 then f.write([7, value.size].pack('L<Q<'), value.pack('C*'))
        end
      end
      offset = 0
      tensors.zip(blobs).each do |(name, dims, type), blob|
        f.write([name.bytesize].pack('Q<'), name, [dims.size].pack('L<'), dims.pack('Q<*'),
                [Citron::GGUF::TYPES.index(type), offset].pack('L<Q<'))
        offset += (blob.bytesize + 31) / 32 * 32
      end
      f.write("\0" * ((32 - f.pos % 32) % 32))
      blobs.each { |blob| f.write(blob, "\0" * ((32 - blob.bytesize % 32) % 32)) }
    end
    path
  end

  def with_model(*args, **options)
    Dir.mktmpdir do |dir|
      yield Citron::GGUF.new(write_model(File.join(dir, 'muse.gguf'), *args, **options))
    end
  end

  def test_neox_rows_invert_the_converters_interleaving
    # The converter maps transformers row s*half+i of each head to file row 2i+s.
    heads, dim = 3, 8
    half = dim / 2
    file_of = {}
    heads.times { |h| 2.times { |s| half.times { |i| file_of[h*dim + s*half + i] = h*dim + 2*i + s } } }
    assert_equal (0...heads*dim).map { |r| file_of.fetch(r) }, Citron::MuseGlimmer.neox_rows(heads, dim)
    assert_equal (0...heads*dim).to_a, Citron::MuseGlimmer.neox_rows(heads, dim).sort
  end

  # Rotating the file's rows in interleaved pairs and then reordering gives
  # the same query as reordering first and rotating channel i with i+half,
  # which is what Citron's RoPE kernel does.
  def test_reordered_rows_turn_interleaved_rope_into_neox_rope
    dim, base, position = 16, 500_000.0, 37
    half = dim / 2
    q = Array.new(dim) { |i| Math.sin(i * 1.7) + 0.1 * i }
    theta = ->(i) { position * base**(-2.0 * i / dim) }
    interleaved = q.dup
    half.times do |i|
      a, b = q[2*i], q[2*i+1]
      interleaved[2*i] = a * Math.cos(theta[i]) - b * Math.sin(theta[i])
      interleaved[2*i+1] = b * Math.cos(theta[i]) + a * Math.sin(theta[i])
    end
    order = Citron::MuseGlimmer.neox_rows(1, dim)
    reordered = order.map { |r| q[r] }
    neox = reordered.each_with_index.map do |x, t|
      pair = t % half
      other = t < half ? reordered[t+half] : reordered[t-half]
      x * Math.cos(theta[pair]) + (t < half ? -other : other) * Math.sin(theta[pair])
    end
    order.each_with_index { |r, t| assert_in_delta interleaved[r], neox[t], 1e-12 }
  end

  def test_spec_reads_the_shape_and_layer_pattern
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model)
      assert_equal [LAYERS, WIDTH, FFN, HEADS, KV_HEADS, HEAD_DIM, WINDOW, VOCAB],
                   [spec.layers, spec.width, spec.ffn, spec.heads, spec.kv_heads, spec.head_dim, spec.window, spec.vocab]
      assert_equal [3], spec.global_layers
      assert_equal [HEAD_DIM, HEAD_DIM, HEAD_DIM, 0], (0...LAYERS).map { |l| spec.rotary_dims(l) }
      assert_in_delta 20.0, spec.softcap
      assert_empty spec.problems
      # Two Q8 blocks of 32 values for each of K and V per layer and token.
      assert_equal 2 * (KV_HEADS*HEAD_DIM/32) * 36, spec.kv_bytes_per_token
    end
  end

  def test_a_period_pattern_marks_every_fourth_layer_global
    with_model({ 'muse-glimmer.attention.sliding_window_pattern' => [4, 4] }) do |model|
      assert_equal [3], Citron::MuseGlimmer::Spec.new(model).global_layers
    end
  end

  def test_problems_name_unreadable_tensors
    with_model(gate_type: 'Q4_0') do |model|
      problems = Citron::MuseGlimmer::Spec.new(model).problems
      assert problems.any? { |line| line.include?('blk.0.attn_gate.weight has type Q4_0') }
      assert problems.any? { |line| line.include?('attn_q is Q8_0 but attn_gate is Q4_0') }
    end
  end

  def test_install_layout_interleaves_query_and_gate_rows_per_head
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      qg = model.tensors.fetch('blk.2.attn_qg.weight')
      kr = model.tensors.fetch('blk.2.attn_kr.weight')
      assert_equal [WIDTH, 2*HEADS*HEAD_DIM], qg.dims
      assert_equal [WIDTH, KV_HEADS*HEAD_DIM], kr.dims
      q, gate, k = %w[attn_q attn_gate attn_k].map { |n| model.tensors.fetch("blk.2.#{n}.weight") }
      order = Citron::MuseGlimmer.neox_rows(HEADS, HEAD_DIM)
      expected = (0...HEADS).flat_map do |h|
        head = (h*HEAD_DIM...(h+1)*HEAD_DIM)
        order[head].map { |r| q.offset + r*Q8_ROW } + head.map { |r| gate.offset + r*Q8_ROW }
      end
      assert_equal expected, qg.row_offsets
      assert_equal Citron::MuseGlimmer.neox_rows(KV_HEADS, HEAD_DIM).map { |r| k.offset + r*Q8_ROW }, kr.row_offsets
      assert_equal 2 * LAYERS, model.tensors.keys.count { |n| n.end_with?('attn_qg.weight', 'attn_kr.weight') }
      assert_same spec.model, model
    end
  end

  # Weights.load fills the GPU arena from a virtual tensor as from a file tensor.
  def test_weights_load_reads_virtual_rows_in_order
    with_model do |model|
      Citron::MuseGlimmer::Spec.new(model).install_layout!
      qg = model.tensors.fetch('blk.1.attn_qg.weight')
      dest = "\0".b * (Q8_ROW * qg.dims[1])
      File.open(model.path, 'rb') { |io| Citron::Weights.load(qg.source_io(io), qg, dest, false) }
      File.open(model.path, 'rb') do |io|
        qg.row_offsets.each_with_index do |off, r|
          io.seek(off)
          assert_equal io.read(Q8_ROW), dest.byteslice(r*Q8_ROW, Q8_ROW), "row #{r}"
        end
      end
    end
  end

  def test_row_source_refuses_partial_rows
    with_model do |model|
      Citron::MuseGlimmer::Spec.new(model).install_layout!
      kr = model.tensors.fetch('blk.0.attn_kr.weight')
      File.open(model.path, 'rb') do |io|
        source = kr.source_io(io)
        source.seek(1)
        assert_raises(ArgumentError) { source.read(Q8_ROW) }
        source.seek(0)
        assert_nil source.read(Q8_ROW * (kr.dims[1] + 1))
      end
    end
  end

  # The decode graph's attention dispatches carry the window for sliding
  # layers and no rotary dimensions for global ones; the head caps logits.
  def test_decoder_records_windows_rotary_and_logit_cap
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      graphs = Citron::MuseGlimmer.graphs(model, spec, 64)
      assert_equal 2, graphs.size
      dispatches = graphs.first.instance_variable_get(:@dispatches)
      windows = dispatches.select { |kernel, _, _| kernel == 1 }.map { |_, _, args| args[10] }
      assert_equal [WINDOW, WINDOW, WINDOW, 0], windows
      rotary = dispatches.select { |kernel, _, args| kernel.zero? && args[0] == 5 }.map { |_, _, args| args[6] }
      assert_equal [HEAD_DIM]*6 + [0, 0], rotary
      # Query rows are read with the [q, gate] stride of each head.
      assert_equal [2*HEAD_DIM, HEAD_DIM]*LAYERS, dispatches.select { |k, _, a| k.zero? && a[0] == 5 }.map { |_, _, a| a[4] }
      cap = graphs.last.instance_variable_get(:@dispatches).find { |kernel, _, args| kernel.zero? && args[0] == 10 }
      assert cap, 'expected the logit cap'
      assert_equal [VOCAB, 0.19611613, 20.0].map { |x| x.is_a?(Float) ? [x].pack('e').unpack1('L<') : x }, cap[2].values_at(4, 5, 6)
    end
  end

  def test_prefill_graphs_record_a_prompt_schedule
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      graph = Citron::MuseGlimmer.graphs(model, spec, 64, batch: 32).first
      shaders = graph.instance_variable_get(:@prompt_kernels).keys.map(&:first).uniq
      assert_equal %w[decode_muse_prompt prepare_prompt prompt_attention_muse tile_prompt], shaders.sort
      narrow = Citron::MuseGlimmer.graphs(model, spec, 64, batch: 8).first
      assert_includes narrow.instance_variable_get(:@prompt_kernels).keys.map(&:first), 'attention_window_prompt'
      assert_raises(ArgumentError) { Citron::MuseGlimmer::Decoder.new(model, spec, [0], 64, batch: 64) }
      assert_raises(ArgumentError) { Citron::MuseGlimmer::Decoder.new(model, spec, [0], 64, batch: 96) }
    end
  end

  # From 128 rows, Q4_K projections run on the cooperative-matrix kernel,
  # the fused SwiGLU as two matrix dispatches and one silu-product op.
  def test_matrix_prefill_splits_the_swiglu_projection
    with_model(matrix_type: 'Q4_K') do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      graph = Citron::MuseGlimmer.graphs(model, spec, 4096, batch: 128).first
      names = graph.instance_variable_get(:@prompt_kernels).invert
      counts = graph.instance_variable_get(:@prompt_dispatches).map { |kernel, *| names.fetch(kernel, [kernel]).first }.tally
      # Per layer: Q/gate, K, V, output, FFN gate, FFN up, FFN down.
      assert_equal 7 * LAYERS, counts['qwen4_backbone_wmma']
      refute counts.key?('tile_prompt')
      # The scratch lies below the prompt parameters, which a write into
      # them would corrupt.
      base = graph.instance_variable_get(:@prompt_base)
      graph.instance_variable_get(:@swiglu).each { |scratch| assert_operator scratch + 128*FFN, :<=, base }
    end
  end

  # A prompt's remainder runs on narrower schedules, matrix ones where
  # the width allows, with the scratch sized for the full batch.
  def test_matrix_prefill_records_tail_schedules
    with_model(matrix_type: 'Q4_K') do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      graph = Citron::MuseGlimmer.graphs(model, spec, 4096, batch: 512).first
      assert_equal [[256, 2], [128, 3], [32, 4], [16, 5], [8, 6]], graph.tail_modes
      tails = graph.instance_variable_get(:@tails)
      names = graph.instance_variable_get(:@prompt_kernels).invert
      kernels = ->(dispatches) { dispatches.map { |kernel, *| names.fetch(kernel, [kernel]).first }.tally }
      assert_equal 7 * LAYERS, kernels.(tails.fetch(3).last)['qwen4_backbone_wmma']
      # Q/gate, K, V, output, fused FFN gate and up, FFN down.
      assert_equal 6 * LAYERS, kernels.(tails.fetch(4).last)['tile_prompt']
      base = graph.instance_variable_get(:@prompt_base)
      graph.instance_variable_get(:@swiglu).each { |scratch| assert_operator scratch + 512*FFN, :<=, base }
      assert_empty Citron::MuseGlimmer.graphs(model, spec, 4096, batch: 32).first.tail_modes
    end
  end

  # From 16 rows, attention runs on matrix tiles of 128 keys, with each
  # layer's window (0 for the global layer) after Graph's push constants.
  def test_matrix_attention_passes_each_layers_window
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      graph = Citron::MuseGlimmer.graphs(model, spec, 512, batch: 32).first
      kernel = graph.instance_variable_get(:@prompt_kernels).fetch(['prompt_attention_muse', nil, nil])
      windows = graph.instance_variable_get(:@prompt_dispatches).select { |k, *| k == kernel }.map { |_, params, *| params.unpack('L16')[9] }
      # One dispatch per layer here: 32 rows and four splits of 128 keys.
      assert_equal [WINDOW]*3 + [0], windows
      scratch = graph.instance_variable_get(:@matrix_scratch)
      assert_equal 1, graph.instance_variable_get(:@matrix_partials).values.map { |entry| entry[0, 1] + entry[3, 2] }.uniq.size
      assert_equal scratch, graph.instance_variable_get(:@matrix_partials).values.first.values_at(0, 3, 4)
    end
  end

  def test_sliding_layers_dispatch_only_their_window_tiles
    with_model do |model|
      spec = Citron::MuseGlimmer::Spec.new(model).install_layout!
      dispatches = Citron::MuseGlimmer.graphs(model, spec, 4096).first.instance_variable_get(:@dispatches)
      tiles = dispatches.select { |kernel, _, _| kernel == 1 }.map { |_, _, args| args[8] }
      assert_equal [WINDOW/16 + 1]*3 + [4096/16], tiles
    end
  end

  def test_generation_refuses_to_run_muse_for_now
    with_model do |model|
      error = assert_raises(ArgumentError) { Citron::Generation.validate_model(model, 4096) }
      assert_match(/citron-muse-check/, error.message)
    end
  end
end
