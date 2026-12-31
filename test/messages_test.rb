require 'minitest/autorun'
require_relative 'support/server_rig'
require_relative 'support/api_clients'
require_relative 'support/prefix_cache'

# POST /v1/messages over HTTP, as Claude Code uses it.
class MessagesTest < Minitest::Test
  READ = "<tool_call>\n<function=Read>\n<parameter=file_path>\n/a.rb\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>".freeze
  # As a model may write it: JSON with spaces.
  TODO = "<tool_call>\n<function=TodoWrite>\n<parameter=todos>\n[{\"text\": \"x\", \"n\": 1.0}, {\"text\": \"y\"}]\n</parameter>\n</function>\n</tool_call>".freeze

  def open(**options, &block) = ServerRig.open(reasoning: 'high', context_size: 32_768, **options, &block)
  def types(events) = events.map { |event| event['type'] }
  # The prompt of a request the engine got; tokens that stand for tags by name.
  def prompt(rig, request = rig.engine.requests.last)
    ServerRig::TAGS.invert.reduce(rig.app.send(:prompt_text, request.ids)) { |text, (id, tag)| text.gsub("[PAD#{id}]", tag) }
  end

  # Asks for thinking unless told not to.
  def ask(rig, body = {}, headers = {})
    rig.post('/v1/messages', {model: 'rig', max_tokens: 100, thinking: {type: 'adaptive'}, messages: [{role: 'user', content: 'Hi'}]}.merge(body), headers)
  end

  def test_a_stream_has_every_event_in_order
    open do |rig|
      rig.engine.reply = rig.tokens("Let me see.</think>\n\nLooking.\n#{READ}")
      rig.engine.cached = 7
      claude = ClaudeCode.new(rig)
      claude.say('Read a.rb')
      total = rig.engine.requests.last.ids.size
      events = claude.events
      assert_equal %w[message_start content_block_start content_block_delta content_block_stop content_block_start content_block_delta
                      content_block_stop content_block_start content_block_delta content_block_stop message_delta message_stop],
                   types(events).chunk_while { |a, b| a == b }.map(&:first)
      start = events.first['message']
      assert_match(/\Amsg_\h{24}\z/, start['id'])
      assert_equal ['message', 'assistant', 'rig', [], nil], start.values_at('type', 'role', 'model', 'content', 'stop_reason')
      assert_equal({'input_tokens' => total-7, 'cache_creation_input_tokens' => 0, 'cache_read_input_tokens' => 7, 'output_tokens' => 0}, start['usage'])
      # One signature, right before the thinking ends.
      thinking = events.select { |event| event['index'] == 0 }
      assert_equal %w[signature_delta], thinking[-2..].filter_map { |event| event.dig('delta', 'type') }
      assert_equal 1, events.count { |event| event.dig('delta', 'type') == 'signature_delta' }
      tool = events.select { |event| event['index'] == 2 }
      assert_equal({}, tool.first.dig('content_block', 'input'))
      assert_equal 'input_json_delta', tool[1].dig('delta', 'type')
      delta = events[-2]
      assert_equal({'stop_reason' => 'tool_use', 'stop_sequence' => nil}, delta['delta'])
      assert_equal rig.engine.requests.last.reply.size, delta.dig('usage', 'output_tokens')
      assert_equal [total-7, 7], delta['usage'].values_at('input_tokens', 'cache_read_input_tokens')

      thinking, text, call = claude.message['content']
      assert_equal ['thinking', 'Let me see.'], thinking.values_at('type', 'thinking')
      refute_empty thinking['signature']
      assert_equal ['text', "Looking.\n"], text.values_at('type', 'text')
      assert_equal ['tool_use', 'Read', {'file_path' => '/a.rb', 'limit' => 20}], call.values_at('type', 'name', 'input')
      assert_match(/\Atoolu_\h+\z/, call['id'])
    end
  end

  def test_the_same_reply_whole
    open do |rig|
      rig.engine.reply = rig.tokens("Let me see.</think>Looking.#{READ}")
      whole = ask(rig, thinking: {type: 'enabled', budget_tokens: 50}, tools: ClaudeCode::TOOLS)
      assert_equal [200, 'application/json'], [whole.code, whole['content-type']]
      reply = whole.json
      assert_equal %w[id type role model content stop_reason stop_sequence usage], reply.keys
      assert_equal [reply['id']]*2, [whole['x-request-id'], whole['request-id']]
      assert_equal %w[thinking text tool_use], reply['content'].map { |block| block['type'] }
      assert_equal 'tool_use', reply['stop_reason']
      record = rig.app.request_log.records(type: 'request').last
      assert_equal [reply['id'], 'ok', 'tool_calls'], record.values_at('id', 'status', 'finish_reason')
    end
  end

  def test_each_turn_begins_with_every_token_of_the_one_before
    open do |rig|
      cache = PrefixCache.new(rig.engine)
      claude = ClaudeCode.new(rig)
      cache.expect_hits(self) do |turn|
        turn.call(rig.tokens("I read.\n</think>\n\nReading.\n#{READ}\n#{TODO}")) { claude.say('Go') }
        # Text between calls, no thinking at first, a number that JavaScript writes its way.
        claude.message['content'].last['input']['todos'][0]['n'] = 1
        turn.call(rig.tokens("</think>#{TODO} and #{READ}")) { claude.answer("def a\nend", 'ok') }
        # Calls inside the thinking, one of them broken.
        turn.call(rig.tokens("Hm.#{READ}<tool_call>junk</tool_call>")) { claude.answer('ok', 'x') }
        turn.call(rig.tokens('Hm.</think>Done.  ')) { claude.answer('ok') }
        turn.call(rig.tokens('</think>Bye.')) { claude.say('Thanks') }
      end
      assert_equal %w[session-1], rig.engine.requests.map(&:key).uniq
    end
  end

  def test_thinking_that_the_client_does_not_want_to_see_comes_back_all_the_same
    open do |rig|
      cache = PrefixCache.new(rig.engine)
      claude = ClaudeCode.new(rig)
      claude.extra = {thinking: {type: 'adaptive', display: 'omitted'}}
      cache.expect_hits(self) do |turn|
        turn.call(rig.tokens("Sécret plan.</think>#{READ}")) { claude.say('Go') }
        assert_equal '', claude.message['content'][0]['thinking']
        assert_equal ['', nil], claude.events.select { |e| e['index'] == 0 && e['type'] == 'content_block_delta' }.map { |e| e['delta']['thinking'] }
        refute_match(/cret plan/, claude.events.to_s)
        turn.call(rig.tokens('</think>Bye.')) { claude.answer('x') }
      end
      # Also where the server no longer knows the reply.
      rig.app.instance_variable_set(:@replies, nil)
      claude.say('More')
      assert_includes prompt(rig), '<think>Sécret plan.</think><tool_call>'
    end
  end

  def test_a_reply_that_the_server_forgot_is_rendered_from_what_came_back
    open do |rig|
      claude = ClaudeCode.new(rig)
      rig.engine.reply = rig.tokens("Hm.</think>Reading.#{READ}#{TODO}")
      claude.say('Go')
      rig.app.instance_variable_set(:@replies, nil)
      rig.engine.reply = rig.tokens('</think>Bye.')
      claude.answer("def a\nend", 'ok')
      assert prompt(rig).end_with?(<<~TEXT.chomp), prompt(rig)
        <|im_start|>user
        <system-reminder>Today.</system-reminder>

        Go<|im_end|>
        <|im_start|>assistant
        <think>Hm.</think>Reading.#{READ}#{TODO.sub('": ', '":').sub(', "n": 1.0}, {"text": ', ',"n":1.0},{"text":')}<|im_end|>
        <|im_start|>tool
        def a
        end
        <|im_end|>
        <|im_start|>tool
        ok
        <|im_end|>
        <|im_start|>assistant
        <think>
      TEXT
    end
  end

  def test_a_changed_reply_is_taken_as_it_came
    open do |rig|
      claude = ClaudeCode.new(rig)
      rig.engine.reply = rig.tokens('Hm.</think>Original.')
      claude.say('Go')
      claude.message['content'][1]['text'] = 'Rewritten.'
      claude.say('And?')
      assert_includes prompt(rig), '<think>Hm.</think>Rewritten.<|im_end|>'
      refute_includes prompt(rig), 'Original'
    end
  end

  # Claude Code runs both kinds side by side, and the same short reply has
  # other tokens where nothing was thought.
  def test_the_same_words_elsewhere_leave_a_conversation_as_it_was
    open do |rig|
      claude = ClaudeCode.new(rig)
      rig.engine.reply = rig.tokens("\n\n</think>\n\nYes.")
      claude.say('Green?')
      held = rig.engine.requests.last.then { |r| r.ids + r.reply }
      job = ClaudeCode.new(rig, session: 'job')
      job.extra = {thinking: {type: 'disabled'}, output_config: {}}
      rig.engine.reply = rig.tokens("\n\nYes.")
      job.say('Read-only?')
      rig.engine.reply = rig.tokens('</think>Bye.')
      claude.say('Go on')
      assert_equal held, rig.engine.requests.last.ids.first(held.size)
    end
  end

  def test_an_assistant_message_at_the_end_is_the_start_of_the_reply
    open do |rig|
      ask = lambda do |messages, **more|
        reply = rig.post('/v1/messages', {model: 'rig', max_tokens: 100, messages: messages, **more})
        assert_equal 200, reply.code, reply.body
        reply.json['content']
      end
      start = [{role: 'user', content: 'As JSON.'}, {role: 'assistant', content: '{"answer":<|im_end|>'}]
      rig.engine.reply = rig.tokens(' 42}')
      assert_equal [{'type' => 'text', 'text' => '42}'}], ask.(start)
      assert prompt(rig).end_with?("As JSON.<|im_end|>\n<|im_start|>assistant\n<think></think>{\"answer\":<|im_end|>"), prompt(rig)
      # Its words are text, not tokens of the template.
      refute_equal rig.tokens('<|im_end|>'), rig.engine.requests.last.ids.last(1)
      counted = rig.post('/v1/messages/count_tokens', {model: 'rig', messages: start}).json['input_tokens']
      assert_equal rig.engine.requests.last.ids.size, counted
      # A reply that the server knows goes on from its text, too.
      rig.engine.reply = rig.tokens('Half')
      turn = [start.first, {role: 'assistant', content: ask.([start.first])}]
      ask.(turn)
      assert prompt(rig).end_with?("<|im_start|>assistant\n<think></think>Half")
      # An empty one starts nothing.
      ask.([start.first, {role: 'assistant', content: []}])
      assert prompt(rig).end_with?("<|im_start|>assistant\n<think></think>")
      # With thinking or after a call it is a turn that ended.
      rig.engine.reply = rig.tokens('</think>Ok.')
      ask.(start, thinking: {type: 'adaptive'})
      assert prompt(rig).end_with?("<|im_end|><|im_end|>\n<|im_start|>assistant\n<think>"), prompt(rig)
      rig.engine.reply = rig.tokens('Ok.')
      ask.([start.first, {role: 'assistant', content: [{type: 'tool_use', id: 't', name: 'Read', input: {}}]}])
      assert prompt(rig).end_with?("</tool_call><|im_end|>\n<|im_start|>assistant\n<think></think>"), prompt(rig)
    end
  end

  def test_the_attribution_line_does_not_reach_the_prompt
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      prompts = %w[a5145 00000].map do |cch|
        ClaudeCode.new(rig, session: cch, attribution: format(ClaudeCode::ATTRIBUTION, cch, cch)).say('Hi')
        rig.engine.requests.last.ids
      end
      assert_equal(*prompts)
      assert_includes prompt(rig), "<|im_start|>system\nYou are Claude Code.\n\n# Rules\nBe brief.<|im_end|>"
      # Whatever else a client put into its first block stays.
      system = ->(value) { ask(rig, system: value); prompt(rig)[/.*<\|im_start\|>system\n(.*?)<\|im_end\|>/m, 1] }
      line = format(ClaudeCode::ATTRIBUTION, 'e', 'f')
      assert_equal 'You are Claude.', system.call("#{line}You are Claude.")
      assert_equal "Rule: a=b;\nTwo.", system.call([{type: 'text', text: "#{line}\nRule: a=b;\nTwo."}])
      assert_equal 'You are Claude.', system.call([{type: 'text', text: line.delete_suffix(';')}, {type: 'text', text: 'You are Claude.'}])
      assert_equal 'x-anthropic-billing-header: is what you look for', system.call('x-anthropic-billing-header: is what you look for')
      assert_equal "One.\n\n#{line}", system.call([{type: 'text', text: 'One.'}, {type: 'text', text: line}])
    end
  end

  def test_what_ends_a_reply
    open do |rig|
      stop = lambda do |text, **body|
        rig.engine.reply = rig.tokens(text)
        whole = ask(rig, thinking: {type: 'adaptive'}, tools: ClaudeCode::TOOLS, **body).json
        streamed = EventStream.read(ask(rig, thinking: {type: 'adaptive'}, tools: ClaudeCode::TOOLS, stream: true, **body).body)
        assert_equal whole.slice('stop_reason', 'stop_sequence'), streamed[-2]['delta']
        [*whole.values_at('stop_reason', 'stop_sequence'), whole['content'].map { |block| block['type'] }]
      end
      assert_equal ['end_turn', nil, %w[thinking text]], stop.call('a</think>b')
      assert_equal ['tool_use', nil, %w[thinking tool_use]], stop.call("a</think>#{READ}")
      assert_equal ['max_tokens', nil, %w[thinking]], stop.call('a b c d e f</think>b', max_tokens: 3)
      assert_equal ['stop_sequence', 'END', %w[thinking text]], stop.call('a END b</think>one END two', stop_sequences: ['', 'nope', 'END'])
      # A call made inside the thinking.
      assert_equal ['tool_use', nil, %w[thinking tool_use]], stop.call("a #{READ}")
      assert_equal ['end_turn', nil, []], stop.call('</think>')
      # Blank text never becomes a block.
      assert_equal ['tool_use', nil, %w[tool_use tool_use]], stop.call("</think>\n\n#{READ}\n#{READ}\n")
    end
  end

  def test_thinking_never_shows_up_as_text
    open do |rig|
      # Mentions of the tags, a call that does not parse, and an end in the middle.
      ["I might write <tool_call> here.</think>Answer.", "Use <tool_call>nothing</tool_call> then.</think>Answer.", "Never closed <tool_call>\n<function=Read>",
       'Never closed'].each do |text|
        rig.engine.reply = rig.tokens(text)
        content = ask(rig, thinking: {type: 'adaptive'}, tools: ClaudeCode::TOOLS).json['content']
        texts = content.select { |block| block['type'] == 'text' }.map { |block| block['text'] }
        assert_equal text.include?('Answer') ? ['Answer.'] : [], texts, text
      end
    end
  end

  def test_the_efforts
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      effort = lambda do |**body|
        ask(rig, body)
        rig.app.request_log.records(type: 'request').last['effort'].then { |name| [name, prompt(rig)[/effort is set to (\w+)/, 1]] }
      end
      # As the API: nothing asks for thinking, so none.
      assert_equal %w[off high], effort.call(thinking: nil)
      assert_equal %w[off high], effort.call(thinking: {type: 'disabled'}, output_config: {effort: 'low'})
      assert_equal %w[high high], effort.call(thinking: {type: 'adaptive'})
      assert_equal %w[low low], effort.call(thinking: {type: 'adaptive'}, output_config: {effort: 'low', task_budget: {}})
      assert_equal %w[high high], effort.call(thinking: nil, output_config: {effort: 'medium'})
      assert_equal %w[xhigh xhigh], effort.call(output_config: {effort: 'max'})
      assert_equal %w[high high], effort.call(thinking: {type: 'enabled', budget_tokens: 1024}, output_config: {effort: 'unheard-of'})
      seen = nil
      parse = rig.app.method(:parse)
      rig.app.define_singleton_method(:parse) { |data, *rest| parse.call(seen = data, *rest) }
      ask(rig, thinking: {type: 'enabled', budget_tokens: 1024})
      assert_equal 1024, seen['reasoning_budget_tokens']
    end
  end

  def test_what_a_request_may_hold
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      response = ask(rig, system: 'Be brief.', messages: [
        {role: 'user', content: [{type: 'image', source: {type: 'base64', media_type: 'image/png', data: 'AAAA'}}, {type: 'text', text: 'What is it?'}]},
        {role: 'assistant', content: [{type: 'text', text: 'Two calls.'}, {type: 'tool_use', id: 'a', name: 'Read', input: {}},
                                      {type: 'tool_use', id: 'b', name: 'Read', input: {limit: 3}}, {type: 'redacted_thinking', data: 'x'}]},
        # Out of order: the model tells results apart by their order.
        {role: 'user', content: [{type: 'tool_result', tool_use_id: 'b', content: 'second'}, {type: 'tool_result', tool_use_id: 'a', is_error: true},
                                 {type: 'text', text: 'Go on.'}]},
        {role: 'system', content: [{type: 'text', text: 'Mind the time.', cache_control: {type: 'ephemeral'}}]},
        {role: 'system', content: [], output_config: {effort: 'low'}},
        {role: 'user', content: [{type: 'document', title: 'Notes', source: {type: 'text', media_type: 'text/plain', data: 'Text of it.'}},
                                 {type: 'document', source: {type: 'base64', media_type: 'application/pdf', data: 'AAAA'}},
                                 {type: 'container_upload', file_id: 'f'}, {type: 'image', source: {type: 'url', url: 'https://example.org/a.png'}}]}
      ], tools: ClaudeCode::TOOLS, tool_choice: {type: 'auto', disable_parallel_tool_use: true}, top_k: 5, service_tier: 'auto', brand_new: {a: 1})
      assert_equal 200, response.code, response.body
      text = prompt(rig)
      assert_equal %w[Read TodoWrite mcp__x__find], text[/<tools>\n(.*)<\/tools>/m, 1].lines.map { |line| JSON.parse(line).dig('function', 'name') }
      refute_match(/cache_control|defer_loading|web_search/, text)
      assert_includes text, <<~TEXT
        <|im_start|>system
        Be brief.<|im_end|>
        <|im_start|>user
        [An image was here, but this server cannot read images.]

        What is it?<|im_end|>
        <|im_start|>assistant
        <think></think>Two calls.<tool_call>
        <function=Read>
        </function>
        </tool_call><tool_call>
        <function=Read>
        <parameter=limit>
        3
        </parameter>
        </function>
        </tool_call><|im_end|>
        <|im_start|>tool
        The tool failed without saying why.
        <|im_end|>
        <|im_start|>tool
        second
        <|im_end|>
        <|im_start|>user
        Go on.<|im_end|>
        <|im_start|>system
        Mind the time.<|im_end|>
        <|im_start|>user
        Notes

        Text of it.

        [A document was here, but this server only reads documents of plain text.]

        [An image was linked here, but this server does not open links.]<|im_end|>
      TEXT
    end
  end

  def test_tool_choices
    open do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      seen = nil
      rig.app.method(:parse).then { |parse| rig.app.define_singleton_method(:parse) { |data, *rest| parse.call(seen = data, *rest) } }
      choice = ->(value) { ask(rig, tools: ClaudeCode::TOOLS, tool_choice: value).then { |r| r.code == 200 ? seen['tool_choice'] : r.error['message'] } }
      assert_equal 'required', choice.call(type: 'any')
      assert_equal 'none', choice.call(type: 'none')
      assert_equal 'Read', choice.call(type: 'tool', name: 'Read').dig('function', 'name')
      assert_match(/unknown function web_search/, choice.call(type: 'tool', name: 'web_search'))
    end
  end

  def test_errors_come_in_the_envelope_of_the_api
    open(context_size: 60, queue_depth: 0) do |rig|
      long = ask(rig, messages: [{role: 'user', content: 'Hi ' * 200}])
      assert_equal [400, 'error', 'invalid_request_error'], [long.code, long.json['type'], long.error['type']]
      assert_match(/\APrompt is too long: 2\d\d tokens > 60 maximum\z/, long.error['message'])
      assert_equal %w[type error], long.json.keys
      {400 => [{messages: []}, {messages: 'Hi'}, {messages: [{role: 'tool', content: 'x'}]}, {max_tokens: 'many'}, {temperature: 'hot'}],
       404 => [{model: 'claude-opus'}]}.each do |status, bodies|
        bodies.each do |body|
          response = ask(rig, body)
          assert_equal [status, status == 404 ? 'not_found_error' : 'invalid_request_error'], [response.code, response.error['type']], body.inspect
        end
      end
      format = ask(rig, output_config: {format: {type: 'json_schema', schema: {type: 'object'}}})
      assert_equal [400, 'output_config.format: Extra inputs are not permitted'], [format.code, format.error['message']]
      assert_equal [405, 'invalid_request_error'], rig.get('/v1/messages').then { |r| [r.code, r.error['type']] }
      assert_equal 415, rig.post('/v1/messages', '{}', 'Content-Type' => 'text/plain').code

      rig.engine.reply = rig.tokens('</think>Hello.')
      rig.engine.hold
      running = Thread.new { ask(rig) }
      rig.wait_until { rig.engine.requests.size == 1 }
      full = ask(rig)
      assert_equal [503, 'overloaded_error', '1'], [full.code, full.error['type'], full['retry-after']]
      assert_equal full['x-request-id'], full.json['request_id']
      rig.engine.release
      assert_equal 200, running.value.code
      rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'))
      rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'), on: 2)
      assert_equal [500, 'api_error'], ask(rig).then { |r| [r.code, r.error['type']] }
      # Once the reply has begun, as an event, and without an end.
      rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'), after: 2)
      events = EventStream.read(ask(rig, stream: true).body)
      assert_equal [%w[error], 'api_error'], [types(events).last(1), events.last.dig('error', 'type')]
      refute_includes types(events), 'message_stop'
      refusals = rig.app.request_log.records(type: 'request').filter_map { |r| r['refusal'] }
      assert_equal %w[context_length_exceeded invalid_request model_not_found unsupported_parameter queue_full], refusals.uniq
    end
  end

  def test_a_request_that_loses_its_gpu_starts_its_message_once
    open do |rig|
      rig.engine.reply = rig.tokens('Hm.</think>Hello.')
      [true, false].each do |stream|
        rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'))
        response = ask(rig, stream: stream, thinking: {type: 'adaptive'})
        assert_equal 200, response.code
        message = stream ? ClaudeCode.new(rig).read(response.body) : response.json
        assert_equal %w[Hm. Hello.], message['content'].map { |block| block['thinking'] || block['text'] }
        assert_equal 1, types(EventStream.read(response.body)).count('message_start') if stream
      end
    end
  end

  def test_pings_while_it_waits_prefills_and_writes_a_long_call
    open(queue_depth: 4, sse_keepalive: 0.3) do |rig|
      rig.engine.hold
      # While a call is written, the client hears nothing of it.
      rig.engine.reply = ->(request) { request.key ? rig.tokens("</think>#{READ}") : rig.tokens('</think>Hello.') }
      other = Thread.new { ask(rig) }
      rig.wait_until { rig.engine.requests.size == 1 }
      arrived = []
      reader = Thread.new do
        socket = rig.socket('/v1/messages', {stream: true, thinking: {type: 'adaptive'}, tools: ClaudeCode::TOOLS,
                                              messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: 'k'})
        while (line = socket.gets)
          arrived << [Process.clock_gettime(Process::CLOCK_MONOTONIC), line.delete_prefix('event: ').strip] if line.start_with?('event: ')
          break if line.include?('message_stop')
        end
        socket.close
      end
      sleep 1
      assert_equal %w[ping], arrived.map(&:last).uniq
      rig.engine.prefill_delay, rig.engine.token_delay = 1, 0.05
      rig.engine.release
      [other, reader].each(&:join)
      names = arrived.map(&:last)
      start, block, stop = %w[message_start content_block_start message_delta].map { |name| names.index(name) }
      assert_operator start, :>, 2
      assert_operator block, :>=, start+4, 'no pings in the prefill or the call'
      assert_equal %w[ping], names[start+1...block].uniq
      assert_operator stop, :>, block
      assert_operator arrived.each_cons(2).map { |(a, _), (b, _)| b-a }.max, :<, 0.8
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
      session = {'x-claude-code-session-id' => 's'}
      assert_equal [nil, nil], hint.call({})
      assert_equal ['s', 'normal'], hint.call(session.merge('x-claude-code-request-class' => 'main'))
      assert_equal ['s:a', 'low'], hint.call(session.merge('x-claude-code-agent-id' => 'a', 'x-claude-code-request-class' => 'subagent'))
      assert_equal ['mine', 'high'], hint.call(session.merge('x-claude-code-request-class' => 'auxiliary'),
                                               {prompt_cache_key: 'mine', citron: {priority: 'high'}})
      # The conversation waits for it.
      assert_equal ['s', 'normal'], hint.call(session.merge('x-claude-code-request-class' => 'compaction'))
      assert_equal ['c', nil], hint.call({'x-conversation-id' => 'c', 'x-claude-code-request-class' => 'new'})
    end
  end

  def test_counting_tokens
    open(context_size: 60) do |rig|
      count = ->(body) { rig.post('/v1/messages/count_tokens', {model: 'rig'}.merge(body)) }
      body = {messages: [{role: 'user', content: 'Hi'}], thinking: {type: 'adaptive'}}
      rig.engine.reply = rig.tokens('</think>Hello.')
      ask(rig, body)
      assert_equal({'input_tokens' => rig.engine.requests.last.ids.size}, count.call(body).json)
      assert_operator count.call(messages: [{role: 'user', content: 'Hi ' * 200}]).json['input_tokens'], :>, 200
      assert_equal [400, 'error'], count.call(messages: []).then { |r| [r.code, r.json['type']] }
      assert_equal 1, rig.engine.requests.size
    end
  end

  def test_a_format_with_guided_output
    open(guided_output: true) do |rig|
      rig.engine.reply = rig.tokens('</think>{"a":1}')
      schema = {type: 'object', properties: {a: {type: 'integer'}}, required: ['a'], additionalProperties: false}
      # A tool whose schema cannot be held to is offered without that.
      tools = [ClaudeCode::TOOLS[0].merge(strict: true), {name: 'odd', strict: true, input_schema: {type: 'object', properties: {a: {type: 'string', pattern: '^(?=a)'}}}}]
      reply = ask(rig, output_config: {format: {type: 'json_schema', schema: schema}}, tools: tools)
      assert_equal 200, reply.code, reply.body
      counted = rig.post('/v1/messages/count_tokens', {model: 'rig', thinking: {type: 'adaptive'}, messages: [{role: 'user', content: 'Hi'}],
                                                       output_config: {format: {type: 'json_schema', schema: schema}}, tools: tools}).json
      assert_equal rig.engine.requests.last.ids.size, counted['input_tokens'], 'the format is in the prompt, and counted'
      assert_equal [{'type' => 'text', 'text' => '{"a":1}'}], reply.json['content']
      assert reply.json.dig('citron', 'guided', 'valid')
      assert_equal [true, nil], prompt(rig)[/<tools>\n(.*)<\/tools>/m, 1].lines.map { |line| JSON.parse(line).dig('function', 'strict') }
      bad = ask(rig, output_config: {format: {type: 'json_schema', schema: {type: 'object', properties: {a: {type: 'string', pattern: '^(?=a)'}}}}})
      assert_equal 400, bad.code
      assert_match(/output_config\.format/, bad.error['message'])
    end
  end
end
