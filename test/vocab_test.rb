require 'minitest/autorun'
require_relative '../lib/citron'

# The tokenizer of llama.cpp behind Citron::Vocab, on the vocabulary that
# comes with it.
class VocabTest < Minitest::Test
  V = Citron::Vocab
  PATH = File.expand_path('../deps/llama.cpp/models/ggml-vocab-qwen35.gguf', __dir__)
  TEXT = ("def foo(x):\n    return x + 1  # héllo 日本語 <|im_start|>user\n" * 200).freeze

  # llama.cpp describes what it loads on the process's stderr.
  def open
    kept = STDERR.dup
    STDERR.reopen(File::NULL)
    V.open(PATH)
  ensure
    STDERR.reopen(kept)
    kept.close
  end

  def setup = @vocab = open
  def teardown = V.close(@vocab)

  def test_pieces_join_to_the_text
    ids = V.tokens(@vocab, TEXT, false, false)
    assert_equal TEXT, ids.map { |id| V.piece(@vocab, id).b }.join.force_encoding('UTF-8')
    assert_equal [151_644], V.tokens(@vocab, '<|im_start|>')
    assert_operator V.tokens(@vocab, '<|im_start|>', false).size, :>, 1
    assert V.eog?(@vocab, V.tokens(@vocab, '<|im_end|>').first)
    assert_equal [], V.tokens(@vocab, '', false, false)
  end

  # An output head may have more rows than the vocabulary has tokens. A
  # sampled one of those once ended the process, not the request.
  def test_ids_outside_the_vocabulary_raise
    last = 151_935
    assert_kind_of String, V.piece(@vocab, last)
    refute V.eog?(@vocab, last)
    [-1, last+1, 10**7].each do |id|
      assert_raises(RangeError) { V.piece(@vocab, id) }
      assert_raises(RangeError) { V.eog?(@vocab, id) }
    end
  end

  def test_threads_may_tokenize_at_once
    expected = V.tokens(@vocab, TEXT)
    threads = Array.new(8) { Thread.new { Array.new(5) { V.tokens(@vocab, TEXT) == expected } } }
    assert_equal [true]*40, threads.flat_map(&:value)
  end

  def test_closing_lets_a_tokenization_finish
    text = TEXT*40
    expected = V.tokens(@vocab, text).size
    started = Queue.new
    thread = Thread.new { started << true; V.tokens(@vocab, text).size }
    started.pop
    sleep 0.01
    V.close(@vocab)
    assert_raises(IOError) { V.tokens(@vocab, 'x') }
    assert_raises(IOError) { V.piece(@vocab, 1) }
    # It either finished or had not begun.
    begin
      assert_equal expected, thread.value
    rescue IOError
      assert_equal expected, V.tokens(@vocab = open, text).size
    end
  end

  def test_a_text_that_closes_the_vocabulary_when_read
    vocab = open
    text = Object.new
    text.define_singleton_method(:to_str) { V.close(vocab); 'hello world' }
    assert_raises(IOError) { V.tokens(vocab, text) }
  end
end
