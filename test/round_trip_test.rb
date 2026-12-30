require 'minitest/autorun'
require_relative 'support/server_rig'
require_relative 'support/api_clients'

# Replies of every shape go to the clients and come back: each prompt has to
# begin with every token of the prompt before it and its reply, and what was
# thought has to stay apart from what was said.
class RoundTripTest < Minitest::Test
  CALLS = {
    ClaudeCode => ["<tool_call>\n<function=Read>\n<parameter=file_path>\n/a\n</parameter>\n<parameter=limit>\n 5\n</parameter>\n</function>\n</tool_call>",
                   "<tool_call>\n<function=TodoWrite>\n<parameter=todos>\n[{\"b\": 1, \"a\": [1.0, null, \"\\u00e9\"]}]\n</parameter>\n</function>\n</tool_call>"],
    Codex => ["<tool_call>\n<function=exec_command>\n<parameter=cmd>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>",
              "<tool_call>\n<function=apply_patch>\n<parameter=input>\n\n x\n\n</parameter>\n</function>\n</tool_call>",
              '<tool_call><function=mcp__docs__search></function></tool_call>']
  }.freeze
  EXTRA = [{}, {thinking: {type: 'adaptive', display: 'omitted'}}, {thinking: {type: 'disabled'}}].freeze

  def test_random_conversations
    random = Random.new(8)
    ServerRig.open(reasoning: 'high', context_size: 400_000) do |rig|
      60.times do |n|
        kind = CALLS.keys.sample(random: random)
        client = kind == Codex ? kind.new(rig) : kind.new(rig, session: "s#{n}")
        client.extra = EXTRA.sample(random: random) if kind == ClaudeCode
        off = client.extra.dig(:thinking, :type) == 'disabled'
        history = nil
        called = false
        4.times do |turn|
          words = lambda do |mark|
            Array.new(random.rand(4)) { ["#{mark}w ", "\n", '  ', "#{mark}x.", '🍋', '<tool_call>junk</tool_call>', *CALLS[kind]].sample(random: random) }.join
          end
          closed = off || random.rand < 0.9
          text = off ? "A#{turn}." : "R#{turn}.#{words['R']}#{'</think>' if closed}"
          text += words[closed ? 'A' : 'R']
          rig.engine.reply = rig.tokens(text)
          called ? client.answer(*['ok']*9) : client.say("go #{turn}")
          request = rig.engine.requests.last
          assert_equal history, request.ids.first(history.size), text if history
          history = request.ids + request.reply
          thought, said, called = kind == Codex ? parts(client.items) : parts(client.message['content'])
          refute_match(/R[wx]/, said, text)
          refute_match(/A[wx]/, thought, text)
        end
      end
    end
  end

  # What was thought, what was said, and whether a tool was called.
  def parts(list)
    text = ->(*types) { list.select { |part| types.include?(part['type']) }.map { |part| part['text'] || part['thinking'] || part.dig('content', 0, 'text') } }
    said = text.call('text', 'message')
    said.each { |piece| refute_empty piece.strip }
    [text.call('thinking', 'reasoning').join, said.join, list.any? { |part| %w[tool_use function_call custom_tool_call].include?(part['type']) }]
  end
end
