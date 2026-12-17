require 'minitest/autorun'
require_relative '../lib/citron/sampling'

class SamplingTest < Minitest::Test
  def test_presets_and_precedence
    %w[off low high xhigh].each do |effort|
      settings = Citron::Sampling.new(reasoning: effort)
      assert_equal effort == 'off' ? 0.8 : 0.95, settings.top_p
      assert_equal effort == 'off' ? 1.5 : 0, settings.presence_penalty
      assert_equal [20,0,1], [settings.top_k,settings.min_p,settings.repetition_penalty]
      assert_equal effort == 'off' ? 0.7 : 1.0, settings.temperature
      assert_equal settings.temperature, Citron::Sampling.new(reasoning: effort, draft: true).temperature
    end
    assert_equal 0, Citron::Sampling.new(reasoning: 'high', draft: true, temperature: 0).temperature
    settings = Citron::Sampling.new(reasoning: 'off', temperature: 0.7, top_p: 0.9, presence_penalty: 0)
    assert_equal [0.7,0.9,false], [settings.temperature, settings.top_p, settings.penalties?]
  end

  def test_effort_updates_only_template_controls
    text = "First line\nSecond line\n"
    turn = "<|im_start|>user\n#{text}<|im_end|>\n"
    header = "<|im_start|>system\nReasoning effort is set to high."
    assistant = "<|im_start|>assistant\n<think>"
    high = Citron::Sampling.new(reasoning: 'high')
    assert_equal header + "<|im_end|>\n" + turn + assistant, high.format_prompt(text)
    formatted = header + "\n\nTool definitions<|im_end|>\n" + turn + assistant
    off = Citron::Sampling.new(reasoning: 'off')
    assert_equal formatted.sub('high.', 'off.') + '</think>', off.format_prompt(formatted)
    assert_equal formatted, high.format_prompt(off.format_prompt(formatted))
    assert_same formatted, Citron::Sampling.new.format_prompt(formatted)
  end

  def test_plain_input_is_a_chat_turn_by_default
    text = "hello\n"
    sampling = Citron::Sampling.for_prompt(text)
    expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" \
               "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>"
    assert_equal expected, sampling.format_prompt(text)
    assert_equal [0.95, 0.0], [sampling.top_p, sampling.presence_penalty]
    off = Citron::Sampling.for_prompt(text, reasoning: 'off')
    assert_equal expected.sub('high.', 'off.') + '</think>', off.format_prompt(text)
    assert_same expected, Citron::Sampling.for_prompt(expected).format_prompt(expected)
    assert_same text, Citron::Sampling.for_prompt(text, raw_prompt: true).format_prompt(text)
    assert_raises(ArgumentError) { Citron::Sampling.for_prompt(text, reasoning: 'high', raw_prompt: true) }
  end

  def test_min_p_and_nucleus_filter_the_target_and_renormalize
    row = [12,0.0,13,Math.log(0.5),14,Math.log(0.1)].pack('L<e'*3)
    [ {min_p: 0.25}, {top_p: 0.8} ].each do |filter|
      settings = Citron::Sampling.new(temperature: 1, **filter)
      p = settings.target(row)
      assert_equal [12,13], p.keys
      assert_in_delta 2.0/3, p.fetch(12), 1e-6
      assert_in_delta 1, p.values.sum, 1e-6
    end
    assert_equal({12=>1.0}, Citron::Sampling.new(temperature: 1, min_p: 1).target(row))
  end

  def test_invalid_arguments
    [{reasoning: 'medium'}, {temperature: -1}, {reasoning_temperature: -0.1},
     {reasoning_temperature: Float::NAN}, {top_k: 65}, {top_p: 0},
     {min_p: 1.1}, {presence_penalty: Float::NAN}, {repetition_penalty: 0}].each do |args|
      assert_raises(ArgumentError) { Citron::Sampling.new(**args) }
    end
  end

  # Graphs return up to 64 sorted candidates; each request samples from its top_k.
  def test_target_uses_only_the_first_top_k_candidates
    row = (0...64).map { |i| [100+i, 10.0-i*0.01] }.flatten.pack('L<e'*64)
    three = Citron::Sampling.new(top_k: 3, top_p: 1.0, temperature: 1.0)
    assert_equal [100,101,102], three.target(row).keys
    greedy = Citron::Sampling.new(top_k: 20, temperature: 0)
    assert_equal({100=>1.0}, greedy.target(row))
    assert_equal 64, Citron::Sampling.new(top_k: 64, top_p: 1.0).target(row).size
    # A shorter row (a graph recorded for fewer candidates) still works.
    assert_equal 2, Citron::Sampling.new(top_k: 20, top_p: 1.0).target(row.byteslice(0,16)).size
  end
end
