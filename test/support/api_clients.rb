require 'json'

# Stand-ins for coding agents that speak other APIs than chat completions.
# Each sends the fields that the real client sends, reads a stream as it does,
# and builds the next request from what it kept.

# The events of a stream, checked to be framed as both clients want them.
module EventStream
  def self.read(body)
    body.split("\n\n").reject { |frame| frame.start_with?(': ') }.map do |frame|
      name, data = frame.match(/\Aevent: (\S+)\ndata: (.*)\z/)&.captures
      raise "bad frame #{frame.inspect}" unless data
      JSON.parse(data).tap { |event| raise "#{name} is not #{event['type']}" unless event['type'] == name }
    end
  end
end

# Claude Code on POST /v1/messages?beta=true.
class ClaudeCode
  ATTRIBUTION = 'x-anthropic-billing-header: cc_version=2.1.330.%s; cc_entrypoint=cli; cch=%s;'.freeze
  TOOLS = [
    {name: 'Read', description: 'Read a file.', input_schema: {'$schema': 'https://json-schema.org/draft/2020-12/schema', type: 'object',
      properties: {file_path: {type: 'string'}, limit: {type: 'integer'}}, required: ['file_path'], additionalProperties: false}},
    {name: 'TodoWrite', description: 'Write the list.', eager_input_streaming: true, input_schema: {type: 'object',
      properties: {todos: {type: 'array', items: {type: 'object'}}}, required: ['todos']}, cache_control: {type: 'ephemeral', ttl: '1h'}},
    {name: 'mcp__x__find', description: 'Find.', defer_loading: true, input_schema: {type: 'object', properties: {}}},
    {type: 'web_search_20250305', name: 'web_search', max_uses: 8}
  ].freeze

  attr_reader :messages, :events, :message
  attr_accessor :attribution, :extra

  def initialize(rig, session: 'session-1', agent: nil, attribution: format(ATTRIBUTION, 'e51', 'a5145'))
    @rig, @attribution, @extra = rig, attribution, {}
    @headers = {'x-claude-code-session-id' => session, 'x-claude-code-agent-id' => agent, 'anthropic-version' => '2023-06-01',
                'anthropic-beta' => 'context-management-2025-06-27,brand-new-2027-01-01', 'authorization' => 'Bearer local'}.compact
    @messages = []
  end

  def body
    {model: 'rig', max_tokens: 2048, stream: true, temperature: 1,
     system: [({type: 'text', text: @attribution} if @attribution), {type: 'text', text: 'You are Claude Code.', cache_control: {type: 'ephemeral'}},
              {type: 'text', text: "# Rules\nBe brief."}].compact,
     messages: @messages, tools: TOOLS, thinking: {type: 'adaptive'}, output_config: {effort: 'high'},
     context_management: {edits: [{type: 'clear_thinking_20251015', keep: 'all'}]}, metadata: {user_id: '{"session_id":"s"}'},
     diagnostics: {previous_message_id: nil}}.merge(@extra)
  end

  def say(text) = send([{type: 'text', text: '<system-reminder>Today.</system-reminder>'}, {type: 'text', text: text, cache_control: {type: 'ephemeral'}}])

  # results: the text of each call's result, in the order of the calls.
  def answer(*results)
    calls = @message['content'].select { |block| block['type'] == 'tool_use' }
    blocks = calls.zip(results).map { |call, text| {type: 'tool_result', tool_use_id: call['id'], content: [{type: 'text', text: text}]} }
    send(blocks)
  end

  def send(content)
    @messages << {role: 'user', content: content}
    response = @rig.post('/v1/messages?beta=true', body, @headers)
    raise "#{response.code}: #{response.body}" unless response.code == 200
    @message = read(response.body)
    @messages << {role: 'assistant', content: @message['content']}
    @message
  end

  # Puts the message together as the SDK does.
  def read(body)
    @events = EventStream.read(body)
    message = nil
    json = +''
    JSON.parse(JSON.generate(@events)).each do |event|
      case event['type']
      when 'message_start' then message = event['message']
      when 'content_block_start'
        raise 'blocks out of order' unless event['index'] == message['content'].size
        message['content'] << event['content_block']
        json = +''
      when 'content_block_delta'
        block, delta = message['content'].fetch(event['index']), event['delta']
        case delta['type']
        when 'text_delta' then block.fetch('text') << delta['text']
        when 'thinking_delta' then block.fetch('thinking') << delta['thinking']
        when 'signature_delta' then block['signature'] = delta['signature']
        when 'input_json_delta' then json << delta['partial_json']
        end
      when 'content_block_stop'
        block = message['content'].fetch(event['index'])
        block['input'] = JSON.parse(json) if block['type'] == 'tool_use'
      when 'message_delta'
        message.merge!(event['delta'])
        message['usage'].merge!(event['usage'])
      when 'error' then raise event.dig('error', 'message')
      end
    end
    message
  end
end

# Codex on POST /v1/responses.
class Codex
  TOOLS = [
    {type: 'function', name: 'exec_command', description: 'Run it.', strict: false,
     parameters: {type: 'object', properties: {cmd: {type: 'array', items: {type: 'string'}}, yield_ms: {type: 'number'}}, required: ['cmd']}},
    {type: 'custom', name: 'apply_patch', description: 'Edit files.', format: {type: 'grammar', syntax: 'lark', definition: 'start: "*** Begin Patch"'}},
    {type: 'namespace', name: 'mcp__docs__', description: 'Docs.', tools: [
      {type: 'function', name: 'search', description: 'Search.', strict: false, parameters: {type: 'object', properties: {q: {type: 'string'}}}}
    ]},
    {type: 'web_search', external_web_access: true},
    {type: 'tool_search', execution: 'client', description: 'Find tools.', parameters: {type: 'object', properties: {}}}
  ].freeze

  attr_reader :input, :events, :items, :response
  attr_accessor :extra

  def initialize(rig)
    @rig, @extra = rig, {}
    @input = [{type: 'message', role: 'developer', content: [{type: 'input_text', text: 'You are Codex.'}]},
              {type: 'message', role: 'user', content: [{type: 'input_text', text: '<environment_context>/tmp</environment_context>'}]}]
  end

  def body
    {model: 'rig', stream: true, input: @input, tools: TOOLS, tool_choice: 'auto', parallel_tool_calls: true,
     reasoning: {effort: 'high', summary: 'auto'}, store: false, include: ['reasoning.encrypted_content'],
     prompt_cache_key: 'thread-1', text: {verbosity: 'low'}, client_metadata: {a: 'b'}}.merge(@extra)
  end

  def say(text) = send({type: 'message', role: 'user', content: [{type: 'input_text', text: text}]})

  def answer(*results)
    calls = @items.select { |item| item['type'].end_with?('_call') }
    send(*calls.zip(results).map { |call, text| {type: "#{call['type']}_output", call_id: call['call_id'], output: text} })
  end

  def send(*items)
    @input.concat(items)
    response = @rig.post('/v1/responses', body, 'session-id' => 'thread-1', 'thread-id' => 'thread-1', 'accept' => 'text/event-stream')
    raise "#{response.code}: #{response.body}" unless response.code == 200
    @events = EventStream.read(response.body)
    raise 'stream closed before response.completed' unless @events.last['type'] == 'response.completed'
    @response = @events.last['response']
    @items = @events.select { |event| event['type'] == 'response.output_item.done' }.map { |event| event['item'] }
    @input.concat(@items.map { |item| kept(item) })
    @items
  end

  # Codex never sends back a content that holds reasoning_text.
  def kept(item) = item['type'] == 'reasoning' ? item.except('content') : item
end
