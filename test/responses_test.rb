require 'minitest/autorun'
require_relative 'support/server_rig'
require_relative 'support/api_clients'
require_relative 'support/prefix_cache'

# POST /v1/responses over HTTP, as Codex uses it.
class ResponsesTest < Minitest::Test
  # As a model may write it: JSON with spaces.
  EXEC = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\n[\"ls\", \"-l\"]\n</parameter>\n<parameter=yield_ms>\n1.0\n</parameter>\n</function>\n</tool_call>".freeze
  PATCH = "<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n+a \"b\"\n*** End Patch\n</parameter>\n</function>\n</tool_call>".freeze
  SEARCH = "<tool_call>\n<function=mcp__docs__search>\n<parameter=q>\nwörld\n</parameter>\n</function>\n</tool_call>".freeze

  def open(**options, &block) = ServerRig.open(reasoning: 'high', context_size: 32_768, **options, &block)
  def types(events) = events.map { |event| event['type'].delete_prefix('response.') }
  def ask(rig, body = {}, headers = {}) = rig.post('/v1/responses', {model: 'rig', input: 'Hi'}.merge(body), headers)
  def prompt(rig, request = rig.engine.requests.last)
    ServerRig::TAGS.invert.reduce(rig.app.send(:prompt_text, request.ids)) { |text, (id, tag)| text.gsub("[PAD#{id}]", tag) }
  end

  def test_a_stream_has_every_event_in_order
    open do |rig|
      rig.engine.reply = rig.tokens("Let me see.</think>\n\nLooking.#{EXEC}\n#{PATCH}#{SEARCH}")
      rig.engine.cached = 7
      codex = Codex.new(rig)
      reasoning, text, exec, patch, search = codex.say('List it')
      events = codex.events
      assert_equal %w[created in_progress
                      output_item.added reasoning_text.delta reasoning_text.done output_item.done
                      output_item.added content_part.added output_text.delta output_text.done content_part.done output_item.done
                      output_item.added function_call_arguments.delta function_call_arguments.done output_item.done
                      output_item.added custom_tool_call_input.delta custom_tool_call_input.done output_item.done
                      output_item.added function_call_arguments.delta function_call_arguments.done output_item.done completed],
                   types(events).chunk_while { |a, b| a == b }.map(&:first)
      assert_equal (0...events.size).to_a, events.map { |event| event['sequence_number'] }
      assert_equal [0, 1, 2, 3, 4], events.filter_map { |event| event['output_index'] }.uniq
      assert_equal 0, events.find { |event| event['type'] == 'response.reasoning_text.delta' }['content_index']

      assert_equal ['reasoning', [], [{'type' => 'reasoning_text', 'text' => 'Let me see.'}], 'citron:Let me see.'],
                   reasoning.values_at('type', 'summary', 'content', 'encrypted_content')
      assert_equal ['message', 'assistant', 'completed', 'Looking.'], [*text.values_at('type', 'role', 'status'), text.dig('content', 0, 'text')]
      assert_equal ['function_call', 'exec_command', '{"cmd":["ls","-l"],"yield_ms":1.0}'], exec.values_at('type', 'name', 'arguments')
      refute exec.key?('namespace')
      assert_equal ['custom_tool_call', 'apply_patch', "*** Begin Patch\n+a \"b\"\n*** End Patch"], patch.values_at('type', 'name', 'input')
      assert_equal ['search', 'mcp__docs__', '{"q":"wörld"}'], search.values_at('name', 'namespace', 'arguments')
      assert_equal 3, [exec, patch, search].map { |item| item['call_id'] }.uniq.size

      final = codex.response
      assert_equal events.first.dig('response', 'id'), final['id']
      assert_match(/\Aresp_\h{24}\z/, final['id'])
      assert_equal ['completed', codex.items], final.values_at('status', 'output')
      request = rig.engine.requests.last
      size = rig.tokens('Let me see.</think>').size
      assert_equal({'input_tokens' => request.ids.size, 'input_tokens_details' => {'cached_tokens' => 7}, 'output_tokens' => request.reply.size,
                    'output_tokens_details' => {'reasoning_tokens' => size}, 'total_tokens' => request.ids.size+request.reply.size}, final['usage'])
      assert_equal 'thread-1', request.key
    end
  end

  def test_each_turn_begins_with_every_token_of_the_one_before
    open do |rig|
      cache = PrefixCache.new(rig.engine)
      codex = Codex.new(rig)
      cache.expect_hits(self) do |turn|
        turn.call(rig.tokens("I list.\n</think>\n\nListing.\n#{EXEC}\n#{PATCH}#{SEARCH}")) { codex.say('Go') }
        turn.call(rig.tokens("</think>#{EXEC} and #{SEARCH}")) { codex.answer("a\nb", 'Done', [{type: 'input_text', text: 'found'}]) }
        turn.call(rig.tokens('Hm.</think>Done.  ')) { codex.answer('1', '2') }
        turn.call(rig.tokens('</think>Bye.')) { codex.say('Thanks') }
      end
    end
  end

  def test_a_reply_that_the_server_forgot_is_rendered_from_what_came_back
    open do |rig|
      codex = Codex.new(rig)
      rig.engine.reply = rig.tokens("Hm.</think>Listing.#{EXEC}#{PATCH}#{SEARCH}")
      codex.say('Go')
      rig.app.instance_variable_set(:@replies, nil)
      rig.engine.reply = rig.tokens('</think>Bye.')
      codex.answer('one', 'two', 'three')
      assert prompt(rig).end_with?(<<~TEXT.chomp), prompt(rig)
        <|im_start|>system
        You are Codex.<|im_end|>
        <|im_start|>user
        <environment_context>/tmp</environment_context><|im_end|>
        <|im_start|>user
        Go<|im_end|>
        <|im_start|>assistant
        <think>Hm.</think>Listing.#{EXEC.sub('", "', '","')}#{PATCH}#{SEARCH}<|im_end|>
        <|im_start|>tool
        one
        <|im_end|>
        <|im_start|>tool
        two
        <|im_end|>
        <|im_start|>tool
        three
        <|im_end|>
        <|im_start|>assistant
        <think>
      TEXT
      tools = prompt(rig)[/<tools>\n(.*)<\/tools>/m, 1].lines.map { |line| JSON.parse(line)['function'] }
      assert_equal %w[exec_command apply_patch mcp__docs__search], tools.map { |tool| tool['name'] }
      assert_match(/grammar:\nstart: "\*\*\* Begin Patch"/, tools[1]['description'])
    end
  end

  def test_the_same_reply_whole
    open do |rig|
      rig.engine.reply = rig.tokens("Let me see.</think>Looking.#{EXEC}")
      whole = ask(rig, tools: Codex::TOOLS)
      assert_equal [200, 'application/json'], [whole.code, whole['content-type']]
      reply = whole.json
      assert_equal ['response', 'completed', nil, nil], reply.values_at('object', 'status', 'error', 'incomplete_details')
      assert_equal %w[reasoning message function_call], reply['output'].map { |item| item['type'] }
      assert_equal reply['id'], whole['x-request-id']
    end
  end

  def test_a_reply_cut_off_by_its_limit
    open do |rig|
      rig.engine.reply = rig.tokens('Hm.</think>one two three four five')
      limit = rig.tokens('Hm.</think>one two').size
      reply = ask(rig, max_output_tokens: limit).json
      assert_equal ['incomplete', {'reason' => 'max_output_tokens'}], reply.values_at('status', 'incomplete_details')
      assert_equal %w[incomplete one\ two], [reply['output'][1]['status'], reply['output'][1].dig('content', 0, 'text')]
      assert_equal 'response.incomplete', EventStream.read(ask(rig, max_output_tokens: limit, stream: true).body).last['type']
    end
  end

  def test_what_a_request_may_hold
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      response = ask(rig, instructions: 'Be brief.', input: [
        {role: 'user', content: [{type: 'input_text', text: 'Look:'}, {type: 'input_image', image_url: 'data:image/png;base64,AAAA', detail: 'auto'}]},
        # Reasoning of another server, which nobody here can read.
        {type: 'reasoning', id: 'rs_1', summary: [{type: 'summary_text', text: 's'}], encrypted_content: 'gAAAAABcipher'},
        {type: 'function_call', call_id: 'a', name: 'f', arguments: '{"x":1}'},
        {type: 'function_call', call_id: 'b', name: 'search', namespace: 'docs', arguments: 'not json'},
        {type: 'function_call_output', call_id: 'b', output: [{type: 'input_text', text: 'second'}]},
        {type: 'function_call_output', call_id: 'a', output: 'first'},
        {type: 'web_search_call', id: 'ws', status: 'completed'}, {type: 'compaction', encrypted_content: 'x'}, {type: 'from_the_future'},
        {type: 'message', role: 'assistant', content: [{type: 'output_text', text: 'Fine.', annotations: []}]},
        {type: 'additional_tools', role: 'developer', tools: [{type: 'function', name: 'late', parameters: {type: 'object', properties: {}}}]},
        {type: 'message', role: 'developer', content: 'Mind the time.'}
      ], tool_choice: 'auto', store: true, service_tier: 'flex', previous_response_id: nil, brand_new: 1, truncation: 'auto')
      assert_equal 200, response.code, response.body
      text = prompt(rig)
      assert_includes text, '"name":"late"'
      refute_match(/gAAAA/, text)
      assert_includes text, <<~TEXT
        <|im_start|>system
        Be brief.<|im_end|>
        <|im_start|>user
        Look:

        [An image was here, but this server cannot read images.]<|im_end|>
        <|im_start|>assistant
        <think></think><tool_call>
        <function=f>
        <parameter=x>
        1
        </parameter>
        </function>
        </tool_call><tool_call>
        <function=docs__search>
        <parameter=arguments>
        not json
        </parameter>
        </function>
        </tool_call><|im_end|>
        <|im_start|>tool
        first
        <|im_end|>
        <|im_start|>tool
        second
        <|im_end|>
        <|im_start|>assistant
        <think></think>Fine.<|im_end|>
        <|im_start|>system
        Mind the time.<|im_end|>
      TEXT
    end
  end

  def test_efforts_and_tool_choices
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      seen = nil
      rig.app.method(:parse).then { |parse| rig.app.define_singleton_method(:parse) { |data, *rest| parse.call(seen = data, *rest) } }
      effort = ->(value) { ask(rig, reasoning: value); prompt(rig)[/effort is set to (\w+)/, 1] }
      assert_equal %w[high low xhigh high high], [nil, {effort: 'low'}, {effort: 'max'}, {effort: 'medium'}, {effort: nil, summary: 'auto'}].map(&effort)
      choice = ->(value) { ask(rig, tools: Codex::TOOLS, tool_choice: value); seen['tool_choice'] }
      assert_equal 'required', choice.call('required')
      assert_equal 'mcp__docs__search', choice.call(type: 'function', name: 'search', namespace: 'mcp__docs__').dig('function', 'name')
      assert_equal 'required', choice.call(type: 'allowed_tools', mode: 'required', tools: [])
      assert_nil choice.call(type: 'allowed_tools', mode: 'auto', tools: [])
    end
  end

  def test_errors
    open(context_size: 60, queue_depth: 0) do |rig|
      long = ask(rig, input: 'Hi ' * 200)
      assert_equal [400, 'context_length_exceeded'], [long.code, long.error['code']]
      stored = ask(rig, previous_response_id: 'resp_1')
      assert_equal [400, 'unsupported_parameter', 'previous_response_id'], [stored.code, *stored.error.values_at('code', 'param')]
      format = ask(rig, text: {format: {type: 'json_schema', name: 'x', schema: {type: 'object'}}})
      assert_equal [400, 'unsupported_parameter', 'text.format'], [format.code, *format.error.values_at('code', 'param')]
      assert_equal 200, ask(rig, text: {format: {type: 'text'}, verbosity: 'low'}).code
      assert_equal 400, ask(rig, input: []).code
      assert_equal [404, 'model_not_found'], ask(rig, model: 'gpt-6').then { |r| [r.code, r.error['code']] }

      rig.engine.reply = rig.tokens('</think>Hello.')
      rig.engine.hold
      running = Thread.new { ask(rig) }
      rig.wait_until { rig.engine.requests.size == 2 }
      full = ask(rig)
      # The one code by which Codex knows to wait; the logs have ours.
      assert_equal [503, 'server_is_overloaded', '1'], [full.code, full.error['code'], full['retry-after']]
      assert_equal 'queue_full', rig.app.request_log.records(type: 'request').last['refusal']
      rig.engine.release
      running.join
      rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'), after: 2)
      events = EventStream.read(ask(rig, stream: true).body)
      assert_equal ['response.failed', 'failed', 'server_error'],
                   [events.last['type'], events.last.dig('response', 'status'), events.last.dig('response', 'error', 'code')]
    end
  end

  def test_the_keepalive_is_an_event
    open(sse_keepalive: 0.3) do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      rig.engine.prefill_delay = 1
      body = ask(rig, stream: true).body
      refute_match(/^:/, body)
      assert_operator types(EventStream.read(body)).take_while { |type| type != 'output_item.added' }.count('in_progress'), :>=, 2
    end
  end

  def test_the_hints_of_the_headers
    open(client_priority_hints: true) do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      seen = nil
      rig.app.method(:launch).then { |launch| rig.app.define_singleton_method(:launch) { |job, *rest| launch.call(seen = job, *rest) } }
      hint = lambda do |headers, body = {}|
        ask(rig, body, headers)
        [seen.key, seen.extensions['priority']]
      end
      assert_equal [nil, nil], hint.call({})
      assert_equal ['t', nil], hint.call({'session-id' => 's', 'thread-id' => 't'})
      assert_equal ['k', 'low'], hint.call({'session-id' => 's', 'x-openai-subagent' => 'review'}, {prompt_cache_key: 'k'})
    end
  end

  def test_a_format_with_guided_output
    open(guided_output: true) do |rig|
      rig.engine.reply = rig.tokens('</think>{"a":1}')
      schema = {type: 'object', properties: {a: {type: 'integer'}}, required: ['a'], additionalProperties: false}
      reply = ask(rig, text: {format: {type: 'json_schema', name: 'x', strict: true, schema: schema}})
      assert_equal [200, '{"a":1}'], [reply.code, reply.json.dig('output', 0, 'content', 0, 'text')], reply.body
      assert reply.json.dig('citron', 'guided', 'valid')
      bad = ask(rig, text: {format: {type: 'xml'}})
      assert_equal [400, 'text.format'], [bad.code, bad.error['param']]
    end
  end
end
