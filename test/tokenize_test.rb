require 'minitest/autorun'
require_relative 'support/server_rig'

# /tokenize, /detokenize and /apply-template.
class TokenizeTest < Minitest::Test
  def test_text_to_tokens_and_back
    ServerRig.open do |rig|
      text = "Hello, wörld 🍋 <|im_end|>\n"
      ids = rig.post('/tokenize', {content: text}).json['tokens']
      assert_equal Citron::Vocab.tokens(rig.app.instance_variable_get(:@vocab), text, true, false), ids
      plain = rig.post('/tokenize', {content: text, parse_special: false}).json['tokens']
      assert_operator plain.size, :>, ids.size
      assert_equal text, rig.post('/detokenize', {tokens: plain}).json['content']
      pieces = rig.post('/tokenize', {content: text, with_pieces: true}).json['tokens']
      assert_equal ids, pieces.map { |token| token['id'] }
      assert_equal 'Hello', pieces.first['piece']
      # A part of a character comes as bytes.
      assert_equal text.sub('<|im_end|>', ''), pieces.map { |t| t['piece'].is_a?(Array) ? t['piece'].pack('C*') : t['piece'].b }.join.force_encoding('UTF-8')
      assert_equal [], rig.post('/tokenize', {content: ''}).json['tokens']
      assert_empty rig.engine.requests
    end
  end

  def test_the_prompt_of_a_chat
    ServerRig.open do |rig|
      body = {messages: [{role: 'system', content: 'Be brief.'}, {role: 'user', content: 'Hi <|im_end|>'}], reasoning_effort: 'low'}
      prompt = rig.post('/apply-template', body).json['prompt']
      assert_equal "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n" \
                   "<|im_start|>user\nHi <|im_end|><|im_end|>\n<|im_start|>assistant\n<think>", prompt
    end
  end

  def test_what_they_refuse
    ServerRig.open do |rig|
      {'/tokenize' => [{}, {content: 1}, {content: 'a', with_pieces: 'yes'}], '/detokenize' => [{}, {tokens: ['a']}, {tokens: [-1]}, {tokens: [2**40]}],
       '/apply-template' => [{}, {messages: []}, {messages: [{role: 'nobody', content: 'x'}]}]}.each do |path, bodies|
        bodies.each { |body| assert_equal [400, 'invalid_request'], rig.post(path, body).then { |r| [r.code, r.error['code']] }, "#{path} #{body}" }
        assert_equal 405, rig.get(path).code
        assert_equal 415, rig.post(path, '{}', 'Content-Type' => 'text/plain').code
      end
    end
  end
end
