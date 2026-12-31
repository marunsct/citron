require 'minitest/autorun'
require 'minitest/mock'
require 'open3'
require 'tempfile'
require_relative '../lib/citron/draft_check'

class DraftCheckTest < Minitest::Test
  DraftCheck, Tensor = Citron::DraftCheck, Citron::GGUF::Tensor
  Fake = Struct.new(:metadata, :tensors, :path)
  VOCAB = 1024

  # What DraftCheck expects, as a file would have it.
  def drafter
    meta = DraftCheck::HPARAMS.to_h { |name, value| ["dflash.#{name}", value] }
    meta.merge!('general.architecture' => 'dflash', 'dflash.attention.layer_norm_rms_epsilon' => 1e-6, 'dflash.target_layers' => [1, 8, 15, 22, 29],
                'tokenizer.ggml.tokens' => {array_length: VOCAB}, 'tokenizer.ggml.mask_token_id' => 7)
    Fake.new(meta, DraftCheck.tensors(VOCAB).to_h { |name, (dims, types)| [name, Tensor.new(name, dims, types.first, 0)] }, 'draft.gguf')
  end

  def loads?(model)
    Citron::GGUF.stub(:new, model) { Citron::DraftGraph.new('draft.gguf', 8) }
    true
  rescue StandardError
    false
  end

  # The table is the loader's: what one refuses, so does the other.
  def test_agrees_with_the_loader_on_every_item
    check = DraftCheck.new(drafter)
    assert check.ok?, check.problems.inspect
    assert loads?(drafter)
    drafter.metadata.each_key do |key|
      wrong = {'tokenizer.ggml.tokens' => {array_length: 1023}, 'tokenizer.ggml.mask_token_id' => VOCAB}.fetch(key, 3)
      bad = drafter.tap { |model| model.metadata[key] = wrong }
      assert_includes DraftCheck.new(bad).problems.map(&:name), key
      refute loads?(bad), key
    end
    drafter.tensors.each_key do |name|
      bad = drafter.tap { |model| model.tensors[name].type = 'IQ1_S' }
      assert_equal [name], DraftCheck.new(bad).problems.map(&:name)
      refute loads?(bad), name
      bad = drafter.tap { |model| model.tensors[name].dims = [4, 4] }
      refute DraftCheck.new(bad).ok?
      refute loads?(bad), name
    end
    lent = drafter.tap { |model| DraftCheck::SHARED.each { |name| model.tensors.delete(name) } }
    assert DraftCheck.new(lent).ok?
  end

  ROOT = File.expand_path('..', __dir__)

  def test_the_tool_names_what_differs
    out, status = Open3.capture2(File.join(ROOT, 'diagnostics/check-draft-gguf'), File.join(ROOT, 'deps/llama.cpp/models/ggml-vocab-qwen35.gguf'))
    refute status.success?
    assert_match(/items differ\n  BAD  general.architecture +\S+ +expected dflash/, out)
  end

  def test_copy_replay_counts_accepted_tokens
    Tempfile.create('ids') do |file|
      file.write("[#{((1..9).to_a*2).join(',')}]\n{\"prompt\":[1,2,3,4,5,6,7,8],\"output\":[1,2,3,4,5,6,7,9]}\n")
      file.close
      out, status = Open3.capture2(File.join(ROOT, 'diagnostics/replay-copy-draft'), file.path)
      assert status.success?
      # 5 of 9 in the first list; 5, 6 and 7 but not 8 in the second.
      assert_match(/ 2 +22 +2 +9 +8 +4\.00$/, out)
    end
  end
end
