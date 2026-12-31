require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/server_rig'

# What the server makes of a reply: tool calls with missing tags, replies
# without an answer, guided output, and a client that ends the reasoning.
class ServerOutputTest < Minitest::Test
  LOOKUP = {type: 'function', function: {name: 'lookup', parameters: {type: 'object', properties: {q: {type: 'string'}, n: {type: 'integer'}}, required: ['q']}}}.freeze
  BLOCK = "\n<function=lookup>\n<parameter=q>\nabc\n</parameter>\n</function>".freeze

  def reply(rig, text, **body)
    rig.engine.reply = text.is_a?(Array) ? text : rig.tokens(text)
    response = rig.chat('Hi', **body)
    assert_equal 200, response.code, response.body
    choice = response.json['choices'][0]
    [choice['finish_reason'], choice.dig('message', 'content'), choice.dig('message', 'tool_calls')&.map { |c| JSON.parse(c.dig('function', 'arguments')) }]
  end

  def metric(rig, name) = rig.get('/metrics').body[/^#{Regexp.escape(name)} (\d+)$/, 1]&.to_i
  def record(rig) = rig.get('/stats/requests').json.last

  WITHOUT_END = "<tool_call>#{BLOCK}".freeze
  OPEN_FUNCTION = "<tool_call>\n<function=lookup>\n<parameter=q>\nabc\n</parameter>\n</tool_call>".freeze
  AS_JSON = '<tool_call>{"name":"lookup","arguments":{"q":"abc"}}</tool_call>'.freeze
  OPEN_VALUE = "<tool_call>\n<function=lookup>\n<parameter=q>\nabc\n</function></tool_call>".freeze

  def test_a_whole_call_without_its_closing_tag_is_a_call
    {nil => [true, false, false, false], 'off' => [false]*4, 'lenient' => [true, true, true, false]}.each do |mode, expected|
      ServerRig.open(**(mode ? {tool_call_recovery: mode} : {})) do |rig|
        [WITHOUT_END, OPEN_FUNCTION, AS_JSON, OPEN_VALUE].zip(expected).each do |text, call|
          got = reply(rig, text, tools: [LOOKUP])
          assert_equal call ? ['tool_calls', nil, [{'q' => 'abc'}]] : ['stop', text, nil], got, "#{mode.inspect}: #{text}"
        end
        found = expected.count(true)
        assert_equal [0, found, 4-found], %w[parsed recovered unparsed].map { |r| metric(rig, %(citron_tool_calls_total{result="#{r}"})) }
        assert_match(/tool call stayed text \(unparsed\): "\\n<function=lookup>/, rig.log)
        assert_equal({'unparsed' => 1}, record(rig)['tool_calls'])
      end
    end
  end

  def test_recovery_leaves_other_replies_alone
    ServerRig.open(tool_call_recovery: 'lenient') do |rig|
      # Cut off before a required parameter, an unknown tool, no tools at all.
      text = "<tool_call>\n<function=lookup>\n"
      assert_equal ['stop', text, nil], reply(rig, text, tools: [LOOKUP])
      text = "<tool_call>\n<function=remove>\n</function></tool_call>"
      assert_equal ['stop', text, nil], reply(rig, text, tools: [LOOKUP])
      assert_equal 1, metric(rig, 'citron_tool_calls_total{result="schema_invalid"}')
      assert_nil reply(rig, WITHOUT_END)[2]
      # Several calls, the last one open; and one that the limit cut off.
      assert_equal 2, reply(rig, "<tool_call>#{BLOCK}</tool_call><tool_call>#{BLOCK}", tools: [LOOKUP])[2].size
      size = rig.tokens(WITHOUT_END).size
      assert_equal ['length', nil], reply(rig, WITHOUT_END, tools: [LOOKUP], max_tokens: size-2).values_at(0, 2)
      assert_equal 1, metric(rig, 'citron_tool_calls_total{result="unparsed"}'), 'a call that the limit cut is no broken one'
    end
  end

  # A value that holds the end of a call itself, such as a file about them:
  # cut there, the call looks whole.
  def test_a_call_that_the_limit_cut_is_never_recovered
    inside = "<tool_call>\n<function=lookup>\n<parameter=q>\ncat <<EOF\n<parameter=q>\nx\n</parameter>\n</function>"
    rest = "\nEOF\n</parameter>\n</function></tool_call>"
    [nil, 'safe', 'lenient'].each do |mode|
      [{}, {reasoning: 'high'}].each do |options|
        ServerRig.open(**options, **(mode ? {tool_call_recovery: mode} : {})) do |rig|
          opening = options.empty? ? '' : 'So.</think>'
          cut = rig.tokens(opening+inside)
          assert_equal ['tool_calls', nil, [{'q' => "cat <<EOF\n<parameter=q>\nx\n</parameter>\n</function>\nEOF"}]], reply(rig, cut+rig.tokens(rest), tools: [LOOKUP])
          assert_equal ['length', inside, nil], reply(rig, cut+rig.tokens(rest), tools: [LOOKUP], max_tokens: cut.size)
          assert_equal 0, metric(rig, 'citron_tool_calls_total{result="recovered"}')
          # One token more would have told whether it was whole.
          size = rig.tokens(opening+WITHOUT_END).size
          assert_equal ['length', WITHOUT_END, nil], reply(rig, opening+WITHOUT_END, tools: [LOOKUP], max_tokens: size)
          assert_equal 'tool_calls', reply(rig, opening+WITHOUT_END, tools: [LOOKUP], max_tokens: size+1)[0]
        end
      end
    end
  end

  def test_a_call_the_reasoning_ends_on_needs_no_closing_tag
    ServerRig.open(reasoning: 'high') do |rig|
      assert_equal ['tool_calls', nil, [{'q' => 'abc'}]], reply(rig, "Let me look.#{WITHOUT_END}", tools: [LOOKUP])
      assert_equal ['stop', 'Done.', nil], reply(rig, "Hm.#{WITHOUT_END}</think>Done.", tools: [LOOKUP])
    end
  end

  def test_calls_that_break_their_schema_are_counted
    ServerRig.open do |rig|
      call = ->(value) { "<tool_call>\n<function=lookup>\n#{value}</function>\n</tool_call>" }
      assert_equal [{'n' => 5}], reply(rig, call.("<parameter=n>\n5\n</parameter>\n"), tools: [LOOKUP])[2]
      assert_equal [{'q' => 'a', 'n' => 'five'}], reply(rig, call.("<parameter=q>\na\n</parameter>\n<parameter=n>\nfive\n</parameter>\n"), tools: [LOOKUP])[2]
      reply(rig, call.("<parameter=q>\na\n</parameter>\n<parameter=n>\n5\n</parameter>\n"), tools: [LOOKUP])
      assert_equal [2, 1], %w[schema_invalid parsed].map { |r| metric(rig, %(citron_tool_calls_total{result="#{r}"})) }
    end
  end

  def test_replies_without_an_answer_are_counted
    ServerRig.open(reasoning: 'high') do |rig|
      reply(rig, 'Thinking hard.')
      assert_equal [true, true, 'stop'], record(rig).values_at('empty_reply', 'ended_in_reasoning', 'finish_reason')
      reply(rig, 'Thinking hard. Thinking.', max_tokens: 2)
      reply(rig, 'Hm.</think>')
      assert_equal [true, nil], record(rig).values_at('empty_reply', 'ended_in_reasoning')
      reply(rig, 'Hm.</think>Yes.')
      refute record(rig).key?('empty_reply')
      reply(rig, "Hm.</think><tool_call>#{BLOCK}</tool_call>", tools: [LOOKUP])
      counts = rig.get('/metrics').body.scan(/^citron_replies_total\{kind="(\w+)",finish="(\w+)"\} ([1-9]\d*)$/)
      assert_equal [%w[content stop 1], %w[empty stop 1], %w[reasoning_only length 1], %w[reasoning_only stop 1], %w[tool_call tool_calls 1]], counts.sort
      # Reading a prompt ahead makes no reply.
      reply(rig, 'x', n_predict: 0)
      assert_equal 5, rig.get('/metrics').body.scan(/^citron_replies_total\S* (\d+)$/).flatten.sum(&:to_i)
    end
  end

  def test_repeated_reasoning_is_counted
    ServerRig.open(reasoning: 'high', context_size: 16_384) do |rig|
      looping = (2000..2040).to_a * 90
      rig.engine.reply = looping + rig.tokens('</think>Yes.')
      assert_equal 200, rig.chat.code
      assert_equal 3072, record(rig)['thinking_loop_at']
      assert_equal 1, metric(rig, 'citron_thinking_loops_total')
      refute rig.engine.requests.last.sampling.instance_variable_get(:@watch), 'log only looks'
    end
    ServerRig.open(reasoning: 'high', thinking_loop_detect: 'act') do |rig|
      rig.chat
      assert rig.engine.requests.last.sampling.instance_variable_get(:@watch)
    end
    ServerRig.open(reasoning: 'high', context_size: 16_384, thinking_loop_detect: 'off') do |rig|
      rig.engine.reply = [2000]*4000
      rig.chat
      assert_equal 0, metric(rig, 'citron_thinking_loops_total')
    end
  end

  def settings(rig, **body)
    assert_equal 200, rig.chat('Hi', **body).code
    sampling = rig.engine.requests.last.sampling
    %i[@budget @guard].map { |name| sampling.instance_variable_get(name) }
  end

  def test_the_guard_and_the_default_budget
    ServerRig.open(reasoning: 'high') { |rig| assert_equal [nil, nil], settings(rig, max_tokens: 100) }
    ServerRig.open(reasoning: 'high', reasoning_budget: 50) do |rig|
      assert_equal [50, nil], settings(rig)
      assert_equal [7, nil], settings(rig, reasoning_budget_tokens: 7)
      assert_equal [nil, nil], settings(rig, reasoning_budget_tokens: -1)
    end
    ServerRig.open(reasoning: 'high', thinking_guard: true) do |rig|
      budget, guard = settings(rig, max_tokens: 4000)
      assert_equal 4000-1024, budget
      assert_includes guard.keys, Citron::Vocab.tokens(rig.app.instance_variable_get(:@vocab), '<|im_end|>').first
      assert_equal 50, settings(rig, max_tokens: 100)[0], 'half of a small limit'
      assert_equal 10, settings(rig, max_tokens: 4000, reasoning_budget_tokens: 10)[0]
      assert_equal [nil, nil], settings(rig, max_tokens: 4000, reasoning_effort: 'none')
      # Without a limit of its own, the room in the context is the limit.
      assert_operator settings(rig)[0], :<, 8192-1024
    end
  end

  # The same replies with the sampling of a real engine: candidates come from
  # the block, given what was generated so far.
  def sampled(rig, &candidates)
    vocab = rig.app.instance_variable_get(:@vocab)
    script = lambda do |request|
      state = request.sampling
      # The stand-in vocabulary spells <think> with several tokens.
      state = Citron::Vocab.stub(:tokens, ->(_, text) { [{'<think>' => request.ids.last, '</think>' => ServerRig::TAGS['</think>']}.fetch(text)] }) do
        state.for_generation(vocab, request.ids)
      end if @thinks
      out = []
      while out.size < request.limit
        row = candidates.call(out).each_with_index.map { |id, i| [id, 20.0-i] }
        id = state.sample(row.flatten.pack('L<e'*row.size), Random.new(1))
        break if Citron::Vocab.eog?(vocab, id)
        out << id
        state = state.after_token(id)
      end
      out
    end
    rig.engines.each { |engine| engine.reply = script }
  end

  def test_the_guard_turns_an_early_end_into_an_answer
    [false, true].each do |guard|
      ServerRig.open(reasoning: 'high', thinking_guard: guard) do |rig|
        @thinks = true
        ending = rig.app.send(:end_ids).first
        script = {0 => rig.tokens('No').first(1), 1 => [ending]}
        sampled(rig) { |out| script[out.size] || (out.include?(ServerRig::TAGS['</think>']) && out.size == 2 ? rig.tokens('Yes').first(1) : [ending]) }
        message = rig.chat(temperature: 0).json['choices'][0]['message']
        assert_equal ['No', guard ? 'Yes' : ''], message.values_at('reasoning_content', 'content')
      end
    end
  ensure
    @thinks = false
  end

  FORMAT = {type: 'json_schema', json_schema: {name: 'answer', schema: {type: 'object', properties: {ok: {type: 'boolean'}}, required: ['ok'], additionalProperties: false}}}.freeze

  def test_response_format_is_refused_without_the_flag
    ServerRig.open do |rig|
      refused = rig.chat('Hi', response_format: FORMAT)
      assert_equal [400, 'unsupported_parameter', 'response_format'], [refused.code, *refused.error.values_at('code', 'param')]
      refute_includes rig.get('/props').json.dig('citron', 'features'), 'guided_output'
      # strict is ignored, as ever.
      strict = LOOKUP.merge(function: LOOKUP[:function].merge(strict: true, parameters: {type: 'object', properties: {q: {pattern: 'x'}}}))
      assert_equal 200, rig.chat('Hi', tools: [strict]).code
      assert_nil rig.engine.requests.last.sampling.instance_variable_get(:@guide)
      refute rig.chat('Hi').json.key?('citron')
    end
  end

  def test_a_json_answer_is_guided_and_checked
    ServerRig.open(guided_output: true) do |rig|
      assert_includes rig.get('/props').json.dig('citron', 'features'), 'guided_output'
      words = rig.tokens('Sure! Here it is: maybe') + rig.tokens('{"ok":true}') + rig.tokens(' nope false')
      sampled(rig) { |out| words.rotate(out.size) + rig.app.send(:end_ids) }
      [{temperature: 0}, {temperature: 1, seed: 5}].each do |body|
        json = rig.chat('Hi', response_format: FORMAT, **body).json
        answer = JSON.parse(json.dig('choices', 0, 'message', 'content'))
        assert_equal ['ok'], answer.keys
        assert_equal({'valid' => true, 'forced' => 0, 'fallbacks' => 0}, json.dig('citron', 'guided'))
        refute json['timings'].key?('citron')
      end
      events = rig.chat('Hi', response_format: FORMAT, stream: true, stream_options: {include_usage: true}).events
      assert_equal [{'guided' => {'valid' => true, 'forced' => 0, 'fallbacks' => 0}}], events.grep(Hash).filter_map { |e| e['citron'] }
      assert_equal 3, metric(rig, 'citron_guided_total{kind="json",result="valid"}')
      assert_equal 'valid', record(rig)['guided']
      # Cut off by the limit: a length, not a failure, and not valid.
      json = rig.chat('Hi', response_format: FORMAT, max_tokens: 2).json
      assert_equal ['length', false], [json.dig('choices', 0, 'finish_reason'), json.dig('citron', 'guided', 'valid')]
      bad = rig.chat('Hi', response_format: {type: 'json_schema', json_schema: {schema: {type: 'string', pattern: 'x'}}})
      assert_equal [400, 'guided_schema_unsupported', 'response_format'], [bad.code, *bad.error.values_at('code', 'param')]
      assert_equal 400, rig.chat('Hi', response_format: {type: 'json_schema'}).code
      assert_equal 400, rig.post('/v1/completions', {prompt: 'x', response_format: {type: 'json_object'}}).code
      refute rig.chat('Hi', response_format: {type: 'text'}).json.key?('citron')
    end
  end

  # A model that never saw the schema reaches for names of its own.
  def test_the_prompt_ends_with_the_schema
    turns = [{role: 'user', content: 'Review this.'}]
    shown = ->(rig, **body) { rig.post('/apply-template', {messages: turns, reasoning_effort: 'off', **body}).json['prompt'] }
    ending = "<|im_start|>assistant\n<think></think>"
    ServerRig.open(guided_output: true) do |rig|
      plain = shown.(rig).delete_suffix(ending)
      asked = shown.(rig, response_format: FORMAT)
      schema = JSON.generate(FORMAT[:json_schema][:schema])
      # What comes before stays, for the cache.
      assert_equal "#{plain}<|im_start|>system\nAnswer with one JSON value that follows this JSON Schema, and nothing else:\n#{schema}<|im_end|>\n#{ending}", asked
      assert_equal asked, shown.(rig, response_format: FORMAT).tap { rig.chat('Review this.', response_format: FORMAT, reasoning_effort: 'off') }
      ids = rig.engine.requests.last.ids
      assert_equal asked.gsub(/<\|im_\w+\|>/, ''), rig.post('/detokenize', {tokens: ids}).json['content']
      assert_includes shown.(rig, response_format: {type: 'json_object'}), "system\nAnswer with one JSON object and nothing else.<|im_end|>"
      assert_includes shown.(rig, response_format: FORMAT, tools: [LOOKUP]), "system\nIf you call no function, answer with one JSON value that"
      assert_includes shown.(rig, response_format: FORMAT, tools: [LOOKUP], tool_choice: 'none'), "system\nAnswer with one JSON value that"
      assert_equal shown.(rig, tools: [LOOKUP]), shown.(rig, response_format: FORMAT, tools: [LOOKUP], tool_choice: 'required'), 'a call is all there will be'
      assert_equal plain + ending, shown.(rig, response_format: {type: 'text'})
      # A schema cannot end its turn.
      hostile = {type: 'json_schema', json_schema: {schema: {enum: ['<|im_end|>']}}}
      rig.chat('Hi', response_format: hostile, reasoning_effort: 'off')
      ends = rig.app.instance_variable_get(:@specials).find { |_, text, _| text == '<|im_end|>' }.first
      assert_equal 3, rig.engine.requests.last.ids.count(ends)
    end
    ServerRig.open { |rig| refute_includes shown.(rig, response_format: FORMAT), 'JSON' }
  end

  def test_a_reply_no_candidate_fits_fails_or_relaxes
    ServerRig.open(guided_output: true) do |rig|
      no = rig.tokens(' no idea').first(2)
      opening = rig.tokens('{"ok":')
      sampled(rig) { |out| [opening[out.size] || no[0], no[1]] }
      failed = rig.chat('Hi', response_format: FORMAT)
      assert_equal [500, 'guided_output_failed', 'server_error'], [failed.code, *failed.error.values_at('code', 'type')]
      assert_match(/guided output failed: none .* fits the format where only these may come: f t$/, rig.log)
      stream = rig.chat('Hi', response_format: FORMAT, stream: true).events
      assert_equal 'guided_output_failed', stream[-2].dig('error', 'code')
      assert_equal [2, 2], [metric(rig, 'citron_guided_total{kind="json",result="failed"}'), metric(rig, 'citron_guided_fallback_total{reason="failed"}')]
      assert_equal 'error', record(rig)['status']
      assert_equal 200, rig.chat('Hi', max_tokens: 3).code
    end
    ServerRig.open(guided_output: true, guided_fallback: 'relax') do |rig|
      no, ending = rig.tokens(' no idea').first(2), rig.app.send(:end_ids).first
      opening = rig.tokens('{"ok":')
      sampled(rig) { |out| out.size > opening.size+1 ? [ending] : [opening[out.size] || no[0]] }
      json = rig.chat('Hi', response_format: FORMAT, temperature: 0).json
      assert_equal ['stop', {'valid' => false, 'forced' => 0, 'fallbacks' => 1}], [json.dig('choices', 0, 'finish_reason'), json.dig('citron', 'guided')]
      assert json.dig('choices', 0, 'message', 'content').start_with?('{"ok":')
    end
  end

  # A request that loses its GPU in the middle of its reply runs again on
  # another one. What it says of the reply, and what is counted, is that of
  # the reply the client got.
  def test_a_guided_reply_that_runs_again_starts_over
    ServerRig.open(guided_output: true, gpu_index: [1, 2]) do |rig|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      no, value = rig.tokens(' no idea').first, rig.tokens('true').first
      # Every token but the value is certain and has to be written.
      sampled(rig) { |out| [no, value] + (out.size > 30 ? rig.app.send(:end_ids) : []) }
      once = rig.chat('Hi', response_format: FORMAT, temperature: 0).json
      assert_equal({'ok' => true}, JSON.parse(once.dig('choices', 0, 'message', 'content')))
      assert_operator once.dig('citron', 'guided', 'forced'), :>, 2
      rig.engines.first.fail(Citron::GpuError.new('Vulkan returned -4'), after: 3)
      again = rig.chat('Hi', response_format: FORMAT, temperature: 0).json
      assert_equal 1, rig.engines.last.requests.size
      assert_equal once['citron'], again['citron']
      assert_equal once.dig('choices', 0), again.dig('choices', 0)
      assert_equal ['ok', 'gpu_failure', 'valid'], record(rig).values_at('status', 'requeued', 'guided')
      assert_equal [2, 2*once.dig('citron', 'guided', 'forced'), 2],
                   ['citron_guided_total{kind="json",result="valid"}', 'citron_guided_forced_total', 'citron_replies_total{kind="content",finish="stop"}'].map { |m| metric(rig, m) }

      # The model's fault, not the GPU's: once is enough, and the GPU stays.
      sampled(rig) { |out| [no] }
      free = {type: 'json_schema', json_schema: {schema: {type: 'boolean'}}}
      runs = rig.engines.sum { |engine| engine.requests.size }
      5.times { assert_equal 'guided_output_failed', rig.chat('Hi', response_format: free).error['code'] }
      assert_equal runs+5, rig.engines.sum { |engine| engine.requests.size }
      assert_equal %w[ready ready], rig.get('/props').json['replicas'].map { |r| r['state'] }
      assert_equal ['error', 'failed', nil], record(rig).values_at('status', 'guided', 'requeued')
      assert_equal 1, metric(rig, 'citron_gpu_failures_total{gpu="1"}')

      # A schema that cannot be used is a refusal like any other.
      pattern = {type: 'json_schema', json_schema: {schema: {type: 'string', pattern: 'x'}}}
      assert_equal 0, metric(rig, 'citron_refusals_total{reason="guided_schema_unsupported"}')
      assert_equal 400, rig.chat('Hi', response_format: pattern).code
      assert_equal 1, metric(rig, 'citron_refusals_total{reason="guided_schema_unsupported"}')
      assert_equal %w[refused guided_schema_unsupported], record(rig).values_at('status', 'refusal')

      # A prompt read ahead has no reply to find fault with.
      refute rig.chat('Hi', response_format: FORMAT, n_predict: 0).json.key?('citron')
      assert_equal 0, metric(rig, 'citron_guided_total{kind="json",result="invalid"}').to_i
    end
  end

  # A client that ended the reasoning meant the request, not one run of it.
  def test_the_reasoning_stays_ended_when_a_request_runs_again
    ServerRig.open(reasoning: 'high', gpu_index: [1, 2]) do |rig|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      rig.engines.each { |engine| engine.reply = rig.tokens('Hm.</think>Yes.') }
      first, second = rig.engines
      first.hold
      second.hold
      first.fail(Citron::GpuError.new('Vulkan returned -4'))
      client = Thread.new { rig.chat }
      rig.wait_until { first.requests.size == 1 }
      id = rig.app.live_requests.first[:id]
      assert_equal 200, rig.post('/v1/chat/completions/control', {id: id, action: 'reasoning_end'}).code
      first.release
      rig.wait_until { second.requests.size == 1 }
      # Still there to be reached, by the same name.
      assert_equal 200, rig.post('/v1/chat/completions/control', {id: id, action: 'reasoning_end'}).code
      assert second.requests.first.sampling.instance_variable_get(:@control).reasoning_ended?
      second.release
      reply = client.value
      assert_equal [200, id], [reply.code, reply['x-request-id']]
      assert_equal 1, metric(rig, 'citron_replies_total{kind="content",finish="stop"}')
      assert_equal 404, rig.post('/v1/chat/completions/control', {id: id, action: 'reasoning_end'}).code
    end
  end

  def test_strict_and_required_calls_are_guided
    strict = {type: 'function', function: {name: 'lookup', strict: true, parameters: {type: 'object', properties: {n: {anyOf: [{type: 'integer'}, {type: 'null'}]}}, required: ['n'], additionalProperties: false}}}
    ServerRig.open(guided_output: true) do |rig|
      start, stop = ServerRig::TAGS.values_at('<tool_call>', '</tool_call>')
      words = rig.tokens("\n<function=lookup>\n<parameter=n>\n12\n</parameter>\n</function>\n") + rig.tokens('oops <function=remove>') + [stop]
      sampled(rig) { |out| out.include?(stop) ? rig.app.send(:end_ids) : out.empty? ? [start] : words.rotate(out.size-1) }
      json = rig.chat('Hi', tools: [strict], temperature: 0).json
      assert_equal 'tool_calls', json.dig('choices', 0, 'finish_reason'), json
      # An optional integer arrives as one.
      assert_equal '{"n":12}', json.dig('choices', 0, 'message', 'tool_calls', 0, 'function', 'arguments')
      assert_equal true, json.dig('citron', 'guided', 'valid')
      assert_equal 1, metric(rig, 'citron_guided_total{kind="tool",result="valid"}')
      assert rig.chat('Hi', tools: [LOOKUP], tool_choice: 'required', max_tokens: 3).json.key?('citron')
      refute rig.chat('Hi', tools: [LOOKUP], max_tokens: 3).json.key?('citron')
      bad = strict.merge(function: strict[:function].merge(parameters: {type: 'object', properties: {n: {type: 'integer', minimum: 1}}}))
      refused = rig.chat('Hi', tools: [LOOKUP, bad])
      assert_equal [400, 'guided_schema_unsupported', 'tools[1].function.parameters'], [refused.code, *refused.error.values_at('code', 'param')]
      # Beside a strict one, a tool that never asked for it is not held to it.
      loose = LOOKUP.merge(function: {name: 'loose', parameters: {type: 'object', properties: {n: {type: 'integer', minimum: 1}}}})
      assert_equal 200, rig.chat('Hi', tools: [strict, loose], max_tokens: 3).code
    end
  end

  def test_a_client_ends_the_reasoning_of_a_running_request
    ServerRig.open(reasoning: 'high') do |rig|
      assert_includes rig.get('/props').json.dig('citron', 'features'), 'control'
      rig.engine.reply = rig.tokens('Hm.</think>Yes.')
      rig.engine.hold
      sock = rig.socket('/v1/chat/completions', {messages: [{role: 'user', content: 'Hi'}], stream: true})
      id = nil
      id = sock.gets[/chatcmpl-\h+/] until id
      rig.wait_until { rig.engine.requests.size == 1 }
      sampling = rig.engine.requests.last.sampling.instance_variable_get(:@control)
      refute sampling.reasoning_ended?
      path = '/v1/chat/completions/control'
      assert_equal [200, {'ok' => true}], rig.post(path, {id: id, action: 'reasoning_end'}).then { |r| [r.code, r.json] }
      assert sampling.reasoning_ended?
      assert_equal 400, rig.post(path, {id: id, action: 'stop'}).code
      assert_equal 400, rig.post(path, {action: 'reasoning_end'}).code
      assert_equal [404, 'not_found'], rig.post(path, {id: 'chatcmpl-0', action: 'reasoning_end'}).then { |r| [r.code, r.error['code']] }
      assert_equal 405, rig.get(path).code
      rig.get('/stats').json
      rig.engine.release
      nil until sock.gets.include?('[DONE]')
      rig.wait_until { rig.post(path, {id: id, action: 'reasoning_end'}).code == 404 }
    ensure
      sock&.close
    end
  end

  # --max-request-seconds: the reply so far, as at a token limit.
  def test_a_reply_ends_at_the_deadline
    text = 'word ' * 400
    ServerRig.open(max_request_seconds: 0.4) do |rig|
      rig.engine.token_delay = 0.005
      rig.engine.reply = rig.tokens(text)
      response = rig.chat.json
      choice = response['choices'][0]
      assert_equal 'length', choice['finish_reason']
      assert_equal({'deadline' => true}, response['citron'])
      assert text.start_with?(choice['message']['content'])
      assert_operator response['usage']['completion_tokens'], :<, 100
      assert_operator response['usage']['completion_tokens'], :>, 3
      assert_equal [true, 'ok', 'length'], record(rig).values_at('deadline', 'status', 'finish_reason')
      assert_equal 1, metric(rig, 'citron_deadline_ends_total')
      events = rig.chat(stream: true).events
      assert_equal [{'deadline' => true}, 'length'], [events[-2]['citron'], events[-2]['choices'][0]['finish_reason']]
      # The other APIs have words of their own for it.
      blocks = rig.post('/v1/messages', {messages: [{role: 'user', content: 'Hi'}], max_tokens: 1000}).json
      assert_equal ['max_tokens', {'deadline' => true}], blocks.values_at('stop_reason', 'citron')
      assert_equal 'incomplete', rig.post('/v1/responses', {input: 'Hi'}).json['status']
      # Within its time, a reply is what it always was.
      rig.engine.reply = rig.tokens('Short.')
      response = rig.chat.json
      assert_equal ['stop', nil], [response['choices'][0]['finish_reason'], response['citron']]
      refute record(rig).key?('deadline')
      assert_equal 4, metric(rig, 'citron_deadline_ends_total')
    end
  end

  # The wait in line does not count. A prompt is read to its end, for the
  # request that sends it again, and gives one token.
  def test_what_the_deadline_does_not_cut
    ServerRig.open(max_request_seconds: 0.3) do |rig|
      rig.engine.reply = rig.tokens('One two three.')
      rig.engine.hold
      first = Thread.new { rig.chat }
      rig.wait_until { rig.engine.requests.size == 1 }
      second = Thread.new { rig.chat }
      rig.wait_until { rig.app.snapshot[:queued] == 1 }
      sleep 0.4
      rig.engine.release
      assert_equal [['length', 'One'], ['stop', 'One two three.']],
                   [first, second].map { |t| t.value.json['choices'][0].then { |c| [c['finish_reason'], c['message']['content']] } }
    end
  end

  # A call that the deadline cuts is no call, as with the token limit.
  def test_a_call_that_the_deadline_cuts
    ServerRig.open(max_request_seconds: 0.2, reasoning: 'high') do |rig|
      rig.engine.token_delay = 0.03
      text = "Hm.#{WITHOUT_END}#{'x ' * 200}"
      finish, content, calls = reply(rig, text, tools: [LOOKUP])
      assert_equal ['length', nil], [finish, calls]
      assert_empty content.to_s
      assert_equal 0, metric(rig, 'citron_tool_calls_total{result="unparsed"}')
    end
  end

  TWICE = "<tool_call>#{BLOCK}</tool_call>\n<tool_call>#{BLOCK.sub('abc', 'def')}</tool_call>".freeze

  def test_one_tool_call_for_those_who_ask
    one, two = ['tool_calls', [{'q' => 'abc'}]], ['tool_calls', [{'q' => 'abc'}, {'q' => 'def'}]]
    [[{}, two], [{honor_parallel_tool_calls: true}, one]].each do |options, expected|
      ServerRig.open(**options) do |rig|
        assert_equal two, reply(rig, TWICE, tools: [LOOKUP]).values_at(0, 2)
        assert_equal two, reply(rig, TWICE, tools: [LOOKUP], parallel_tool_calls: true).values_at(0, 2)
        assert_equal expected, reply(rig, TWICE, tools: [LOOKUP], parallel_tool_calls: false).values_at(0, 2)
        tokens = rig.engine.stats[:tokens]
        # The text before the call stays, and what comes after is not generated.
        assert_equal ['tool_calls', 'So:', expected.last], reply(rig, "So: #{TWICE}", tools: [LOOKUP], parallel_tool_calls: false).then { |a, b, c| [a, b.strip, c] }
        assert_operator rig.engine.stats[:tokens]-tokens, options.empty? ? :== : :<, rig.tokens("So: #{TWICE}").size
        tool = {name: 'lookup', input_schema: LOOKUP[:function][:parameters]}
        blocks = rig.post('/v1/messages', {messages: [{role: 'user', content: 'Hi'}], max_tokens: 1000, tools: [tool],
                                           tool_choice: {type: 'auto', disable_parallel_tool_use: true}}).json['content']
        assert_equal expected.last.size, blocks.count { |b| b['type'] == 'tool_use' }
        items = rig.post('/v1/responses', {input: 'Hi', tools: [{type: 'function', name: 'lookup', parameters: tool[:input_schema]}],
                                           parallel_tool_calls: false}).json['output']
        assert_equal expected.last.size, items.count { |item| item['type'] == 'function_call' }
      end
    end
    # Calls made in the reasoning count once the reply ends on them.
    ServerRig.open(honor_parallel_tool_calls: true, reasoning: 'high') do |rig|
      assert_equal one, reply(rig, "Hm.#{TWICE}", tools: [LOOKUP], parallel_tool_calls: false).values_at(0, 2)
      assert_equal one, reply(rig, "Hm.#{TWICE}</think>", tools: [LOOKUP], parallel_tool_calls: false).values_at(0, 2)
      assert_equal 400, rig.chat(parallel_tool_calls: 'no').code
    end
  end
end
