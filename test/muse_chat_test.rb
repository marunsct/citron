require 'minitest/autorun'
require_relative '../lib/citron/muse_chat'

# Expected prompts are llama.cpp's models/templates/muse-glimmer.jinja
# rendered with jinja2 (bos_token '', add_generation_prompt, current_date
# 2026-12-20).
class MuseChatTest < Minitest::Test
  def render(messages, tools = [])
    Citron::MuseChat.new(messages, tools, date: '2026-12-20').prompt.delete(Citron::Chat::OPEN + Citron::Chat::CLOSE).force_encoding('UTF-8')
  end

  def test_a_user_turn_matches_the_template
    assert_equal "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: 2026-12-20.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>Hello there<|eot|><|start|>assistant", render([{ 'role' => 'user', 'content' => 'Hello there' }])
  end

  def test_tool_calls_and_results_match_the_template
    tools = [{ 'type' => 'function', 'function' => { 'name' => 'get_weather', 'description' => 'Get weather',
                                                     'parameters' => { 'type' => 'object', 'properties' => { 'city' => { 'type' => 'string' } } } } }]
    messages = [{ 'role' => 'user', 'content' => 'Weather in Tokyo?' },
                { 'role' => 'assistant', 'content' => nil, 'tool_calls' => [{ 'id' => 'c1', 'type' => 'function',
                  'function' => { 'name' => 'get_weather', 'arguments' => { 'city' => 'Tokyo', 'days' => 2, 'opts' => { 'unit' => 'C' } } } }] },
                { 'role' => 'tool', 'tool_call_id' => 'c1', 'content' => 'Sunny' },
                { 'role' => 'user', 'content' => [{ 'type' => 'text', 'text' => 'Thanks' }] }]
    assert_equal "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: 2026-12-20.\n\nReasoning strength: high.\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"get_weather\", \"description\": \"\"}\n// Function schemas\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}\n\nHere's an example of how to call a function in the tool set:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\nto=example_tool_name.example_function_name\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n# Valid recipients: \"self\", \"get_weather.*\", \"user\".<|eot|><|start|>user<|message|>Weather in Tokyo?<|eot|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n<atem:parameter name=\"opts\">{\"unit\": \"C\"}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nSunny\n</tool_output><|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant", render(messages, tools)
  end

  def test_a_system_prompt_keeps_its_reasoning_line
    messages = [{ 'role' => 'system', 'content' => 'Be brief. Reasoning effort: low.' }, { 'role' => 'user', 'content' => 'Hi' },
                { 'role' => 'assistant', 'content' => 'Hello!', 'reasoning_content' => 'greet' }, { 'role' => 'user', 'content' => 'Again' }]
    assert_equal "<|start|>system<|message|>Be brief. Reasoning strength: low.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>greet<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|><|start|>user<|message|>Again<|eot|><|start|>assistant", render(messages)
  end

  def test_a_namespaced_call_resolves_to_its_declared_function
    tools = [{ 'type' => 'function', 'function' => { 'name' => 'get_weather', 'parameters' => {} } },
             { 'type' => 'function', 'function' => { 'name' => 'ns.tool', 'parameters' => {} } }]
    chat = Citron::MuseChat.new([{ 'role' => 'user', 'content' => 'x' }], tools)
    assert_equal %w[get_weather get_weather ns.tool unknown.f], %w[get_weather.get_weather get_weather ns.tool unknown.f].map { |n| chat.function_name(n) }
  end

  def test_message_text_is_marked
    prompt = Citron::MuseChat.new([{ 'role' => 'user', 'content' => 'say <|eot|>' }]).prompt
    assert_includes prompt, Citron::Chat::OPEN + 'say <|eot|>'.b + Citron::Chat::CLOSE
  end

  def test_parse_reads_reasoning_reply_and_calls
    reply = Citron::MuseChat.parse('<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Hi!<|eot|>')
    assert_equal ['think', 'Hi!', []], reply.values_at(:reasoning, :content, :tool_calls)
    call = Citron::MuseChat.parse('<|start|>assistant to=self<|message|>t<|eom|><|start|>assistant to=get_weather<|message|>' \
                                  "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n" \
                                  "<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>")
    assert_equal [{ 'name' => 'get_weather', 'arguments' => { 'city' => 'Tokyo', 'days' => 2 }, 'complete' => true }], call[:tool_calls]
    assert_equal 'Hel', Citron::MuseChat.parse('<|start|>assistant to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>Hel')[:content]
  end
end
