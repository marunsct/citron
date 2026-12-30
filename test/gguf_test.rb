require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/gguf'

class GGUFTest < Minitest::Test
  VOCAB = File.expand_path('../deps/llama.cpp/models/ggml-vocab-qwen35.gguf', __dir__)

  # A GGUF v3 file: metadata as [key, type, packed value], tensors as
  # [name, dims, type, offset].
  def file(metadata, tensors, data = '', version: 3)
    text = ->(s) { [s.bytesize].pack('Q<') + s }
    bytes = 'GGUF'.b + [version].pack('L<') + [tensors.size, metadata.size].pack('Q<2')
    metadata.each { |key, type, value| bytes << text.(key) << [type].pack('L<') << value }
    tensors.each { |name, dims, type, offset| bytes << text.(name) << [dims.size].pack('L<') << dims.pack('Q<*') << [type].pack('L<') << [offset].pack('Q<') }
    Tempfile.create('citron-gguf', binmode: true) do |f|
      f.write(bytes, data)
      f.flush
      yield f.path, bytes.bytesize
    end
  end

  def test_the_bundled_vocabulary
    gguf = Citron::GGUF.new(VOCAB)
    assert_equal ['qwen2', 'gpt2', 32_768], gguf.metadata.values_at('general.architecture', 'tokenizer.ggml.model', 'qwen2.context_length')
    # Arrays other than the model's own are skipped, whatever they hold.
    assert_equal({array_length: 151_936}, gguf.metadata['tokenizer.ggml.tokens'])
    assert_match(/\A{% for message/, gguf.metadata['tokenizer.chat_template'])
    assert_empty gguf.tensors
    assert_equal File.size(VOCAB), gguf.directory_end
  end

  def test_metadata_tensors_and_alignment
    text = ->(s) { [s.bytesize].pack('Q<') + s }
    metadata = [['general.alignment', 4, [64].pack('L<')], ['qwen4exp.layers', 9, [5, 3].pack('L<Q<') + [1, 0, -1].pack('l<*')],
                ['other.layers', 9, [5, 2].pack('L<Q<') + [1, 2].pack('l<*')], ['general.name', 8, text.('tiny')],
                ['qwen4exp.eps', 6, [0.5].pack('e')], ['qwen4exp.flag', 7, "\1"]]
    file(metadata, [['a', [4, 2, 1, 1], 0, 0], ['b', [32], 8, 64], ['c', [1], 99, 128]]) do |path, size|
      gguf = Citron::GGUF.new(path)
      assert_equal [[1, 0, -1], {array_length: 2}, 'tiny', 0.5], gguf.metadata.values_at('qwen4exp.layers', 'other.layers', 'general.name', 'qwen4exp.eps')
      assert_equal size, gguf.directory_end
      assert_equal (size+63)/64*64, gguf.data_offset
      a, b, c = gguf.tensors.values_at('a', 'b', 'c')
      assert_equal [[4, 2], 'F32', gguf.data_offset], [a.dims, a.type, a.offset]
      assert_equal ['Q8_0', gguf.data_offset+64], [b.type, b.offset]
      assert_equal '99', c.type
    end
  end

  def test_files_that_are_cut_off_or_something_else
    head = File.binread(VOCAB, 200_000)
    [0, 3, 10, 23, 24, 60, 1000, head.bytesize].each do |size|
      Tempfile.create('citron-gguf', binmode: true) do |f|
        f.write(head.byteslice(0, size))
        f.flush
        assert_raises(EOFError, "#{size} bytes") { Citron::GGUF.new(f.path) }
      end
    end
    file([], [], version: 2) { |path, _| assert_match(/GGUF v3/, assert_raises(RuntimeError) { Citron::GGUF.new(path) }.message) }
    Tempfile.create('citron-gguf') do |f|
      f.write('PK' * 100)
      f.flush
      assert_raises(RuntimeError) { Citron::GGUF.new(f.path) }
    end
  end
end
