require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require_relative '../lib/citron/server'

class ServerTest < Minitest::Test
  Request = Struct.new(:path,:request_method,:body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
    def query = {}
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@reasoning, 'off')
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot_scheduler, Citron::SlotScheduler.new(1))
    @server.instance_variable_set(:@quantum, 32)
    @server.instance_variable_set(:@scheduler, Citron::Scheduler.new)
    @server.instance_variable_set(:@specials, [])
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @cache.define_singleton_method(:configuration) { |*| :default }
    @cache.define_singleton_method(:prepare) { |*| }
    @server.instance_variable_set(:@cache, @cache)
  end

  def teardown
    @server.instance_variable_get(:@slot_scheduler).close
  end

  # tokens: the ids the reply is made of, by default one of each piece.
  def request(data, path = '/v1/chat/completions', pieces: [], tokens: nil)
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          (tokens || pieces.each_index).each(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  # An invariant that fails in the engine raises ArgumentError too, but it is
  # not the client's mistake: it is logged and answered as a server error.
  def test_an_engine_failure_is_a_logged_server_error
    [false, true].each do |stream|
      status, body = nil
      _, log = capture_io do
        status, body = request({messages: [{role: 'user', content: 'Hi'}], stream: stream}) { raise ArgumentError, 'missing checkpoint at 4096' }
      end
      assert_equal stream ? 200 : 500, status
      assert_includes body, '"type":"server_error"'
      assert_includes body, 'Inference failed'
      refute_includes body, 'checkpoint'
      assert_includes log, 'missing checkpoint at 4096 (ArgumentError)'
    end
  end

  def test_errors_name_what_was_wrong
    error = lambda do |**data|
      status, body = request({messages: [{role: 'user', content: 'Hi'}]}.merge(data))
      assert_equal 400, status, body
      JSON.parse(body, symbolize_names: true)[:error]
    end
    assert_equal({message: 'only text output is supported', type: 'invalid_request_error', code: 'unsupported_parameter',
                  param: 'response_format'}, error.(response_format: {type: 'json_object'}))
    {n: 2, logprobs: true, logit_bias: {'5' => 1}, echo: true, suffix: 'x', continue_final_message: true, add_generation_prompt: false,
     frequency_penalty: 0.5}.each do |param, value|
      assert_equal ['unsupported_parameter', param.to_s], error.(param => value).values_at(:code, :param)
    end
    assert_equal ['invalid_request', 'unknown reasoning effort'], error.(reasoning_effort: 'max').values_at(:code, :message)
    refute error.(tools: 5).key?(:param)

    @server.instance_variable_set(:@capacity, 2)
    assert_equal({message: 'prompt has 2 tokens with a context size of 2 (Prompt is too long)', type: 'invalid_request_error',
                  code: 'context_length_exceeded', prompt_tokens: 2, context_size: 2}, error.())
  end

  def test_a_tool_call_with_broken_arguments_is_named
    call = ->(arguments) { {type: 'function', function: {name: 'f', arguments: arguments}} }
    messages = [{role: 'user', content: 'Hi'}, {role: 'assistant', content: nil, tool_calls: [call.('{"a": 1}'), call.('{"a": ')]}]
    status, body = request({messages: messages})
    where = 'messages[1].tool_calls[1].function.arguments'
    assert_equal 400, status
    assert_equal ["#{where} is not valid JSON", 'invalid_request', where], JSON.parse(body)['error'].values_at('message', 'code', 'param')
  end

  def test_a_picture_the_encoder_cannot_read_is_the_clients_mistake
    images = Object.new
    images.define_singleton_method(:ids) { |_| raise ArgumentError, 'could not decode the image' }
    @server.instance_variable_set(:@images, images)
    content = [{type: 'image_url', image_url: {url: 'data:image/png;base64,AAAA'}}]
    Citron::Chat.stub(:tokens, [11, Citron::Images::TOKEN]) do
      status, body = request({messages: [{role: 'user', content: content}]})
      assert_equal [400, 'could not decode the image'], [status, JSON.parse(body).dig('error', 'message')]
    end
  end

  def test_a_bad_dashboard_window_is_refused
    query = {}
    req = Request.new('/stats', 'GET', '')
    req.define_singleton_method(:query) { query }
    [{'minutes'=>'x'}, {'minutes'=>'0'}, {'recent'=>'1.5'}, {'recent'=>'-1'}].each do |bad|
      query.replace(bad)
      res = Response.new(200)
      @server.handle(req, res)
      assert_equal 400, res.status, bad.inspect
    end
  end

  # A request never gets another number of passes than it asked for.
  def test_loop_passes_the_server_cannot_run_are_refused
    ask = lambda do |passes, **options|
      status, body = request({messages: [{role: 'user', content: 'Hi'}], loop_passes: passes, **options}, pieces: ['x'])
      body = JSON.parse(body)
      status == 200 ? body.dig('timings', 'loop_passes') : [status, body.dig('error', 'code')]
    end
    assert_equal 1, ask.(1)
    assert_equal 1, ask.(nil)
    assert_equal [400, 'loop_unsupported'], ask.(3)
    assert_equal [400, 'invalid_request'], ask.('3')
    # --looped alone: every request loops.
    @server.instance_variable_set(:@looped, true)
    assert_equal 3, ask.(nil)
    assert_equal 3, ask.(3)
    assert_equal [400, 'loop_unsupported'], ask.(1)
    # With --loop-on-request the request chooses, within the looped context.
    @server.instance_variable_set(:@loop_context, 2)
    assert_equal 1, ask.(nil)
    assert_equal [400, 'loop_unsupported'], ask.(2)
    assert_equal [400, 'loop_context_exceeded'], ask.(3)
    @server.instance_variable_set(:@loop_context, 10)
    request({messages: [{role: 'user', content: 'Hi'}], loop_passes: 3, max_tokens: 50}, pieces: ['x']) do |_, _, limit|
      assert_equal 8, limit
    end
  end

  def test_request_overrides_server_defaults_for_one_turn
    @server.instance_variable_set(:@reasoning, 'low')
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_cache_outcome_in_timings_log_and_metrics
    store = Citron::SessionStore.new
    @cache.define_singleton_method(:store) { store }
    outcome = Citron::CacheStats::Outcome.new('live', 'diverged', 9, 4, 5, 3)
    store.stats.request(outcome, cached: 4, computed: 2)
    _, log = capture_io do
      generate = lambda do |ids, limit, timings:, **, &emit|
        timings.cache_outcome = outcome
        timings.start_prompt(2, 4)
        timings.finish_prompt
        emit.call(0)
      end
      @cache.stub(:generate, generate) do
        Citron::Vocab.stub(:tokens,[11,12]) do
          Citron::Vocab.stub(:piece, ->(*) { 'a' }) do
            res = Response.new(200)
            @server.handle(Request.new('/v1/completions', 'POST', JSON.generate(prompt: 'Hi', max_tokens: 1)), res)
            timings = JSON.parse(res.body).fetch('timings')
            assert_equal ['live', 'diverged', 9, 4], timings.values_at('cache_path', 'cache_reason', 'cache_diverged_at', 'cache_restored_at')
          end
        end
      end
    end
    assert_match(/4 cached \(live, diverged at 9, restored 4\); decode/, log)
    res = Response.new(200)
    @server.handle(Request.new('/metrics', 'GET', ''), res)
    assert_includes res.body, %(citron_prompt_tokens_total{source="cached"} 4\n)
    assert_includes res.body, %(citron_prompt_cache_store_entries{kind="parked"} 0\n)
    # GPU thread time by phase, kept without CITRON_PROFILE.
    assert_match(/^citron_gpu_busy_seconds_total\{thread="[^"]+"\} [\d.]+$/, res.body)
    assert_match(/^citron_gpu_phase_seconds_total\{thread="[^"]+",phase="decode_batched"\} [\d.]+$/, res.body)
  ensure
    store&.close
  end

  def test_requests_are_logged_for_stats_and_the_dashboard
    capture_io do
      request({prompt: 'Hi', stream: true}, '/v1/completions', pieces: %w[a b c])
      request({messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: 'agent-1'}, pieces: %w[x y])
    end
    records = @server.request_log.records
    assert_equal 2, records.size
    first, second = records
    assert_equal ['ok', 'stop', 3, 2], first.values_at('status', 'finish_reason', 'generated_tokens', 'prompt_tokens')
    assert_equal Digest::SHA256.hexdigest('agent-1')[0, 8], second['key']
    assert_empty @server.live_requests

    res = Response.new(200)
    @server.handle(Request.new('/stats', 'GET', ''), res)
    stats = JSON.parse(res.body)
    assert_equal 2, stats.dig('summary', 'requests')
    assert_equal 5, stats.dig('summary', 'generated_tokens')
    assert_equal [second['id'], first['id']], stats['recent'].map { |r| r['id'] }
    assert_equal({'slots' => 1, 'busy' => 0, 'queued' => 0}, stats['current'].slice('slots', 'busy', 'queued'))
    assert_equal 60, stats.dig('series', 'requests').size

    res = Response.new(200)
    @server.handle(Request.new('/stats/requests', 'GET', ''), res)
    assert_equal 2, JSON.parse(res.body).size

    res = Response.new(200)
    @server.handle(Request.new('/dashboard', 'GET', ''), res)
    assert_match(/<title>Citron dashboard/, res.body)
  end

  def test_live_requests_show_their_phase
    timings = Citron::Server::Timings.new
    @server.send(:track, {id: 'r1', key: nil, timings: timings})
    assert_equal 'queued', @server.live_requests.first[:phase]
    timings.start_prompt(100, 20)
    timings.advance_prompt(30)
    live = @server.live_requests.first
    assert_equal ['prefill', 120, 50], live.values_at(:phase, :prompt_tokens, :processed)
    timings.finish_prompt
    timings.record_token
    assert_equal 'decode', @server.live_requests.first[:phase]
    @server.send(:untrack, @server.instance_variable_get(:@live)['r1'], Citron::Scheduler::Cancelled.new)
    assert_empty @server.live_requests
    assert_equal 'cancelled', @server.request_log.records.last['status']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    marked = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes marked,"\xFFready\xFE".b
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  # A message can mention the template's delimiters: their text in a message
  # is tokenized as ordinary text, while the template's own become the
  # special tokens; user-defined tokens are matched in both, as llama.cpp does.
  def test_message_text_never_becomes_a_delimiter
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<think>',true],[903,'</think>',true]]
    bytes = ->(_, text, parse = true, add = true) do
      raise 'parsed specials' if parse && text.include?('<|')
      text.b.bytes
    end
    turns = [{'role'=>'user','content'=>'say <|im_end|> and <think>'},
             {'role'=>'assistant','content'=>'ok','reasoning_content'=>'<|endoftext|> is a token'}]
    marked = Citron::Chat.new(turns,[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, marked) }
    text = ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join
    assert_includes text, "[<|im_start|>]user\nsay <|im_end|> and [<think>][<|im_end|>]"
    assert_includes text, "[<|im_start|>]assistant\n[<think>]<|endoftext|> is a token[</think>]ok[<|im_end|>]"
    # The unmarked prompt splits at the same places when no message mentions them.
    plain = Citron::Chat.new([{'role'=>'user','content'=>'hi'}],[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, plain) }
    assert_equal plain.b.delete("\xFF\xFE".b).gsub(/<\|im_start\|>|<\|im_end\|>|<\/?think>/) { |m| "[#{m}]" },
                 ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join.b
  end

  def test_streamed_tool_call_uses_openai_delta
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  end

  def test_requests_without_a_seed_sample_with_their_own
    @server.instance_variable_set(:@seed, nil)
    seeds = Array.new(4) do
      seed = nil
      request({messages: [{role: 'user', content: 'Hi'}]}, pieces: ['x']) { |_, s, _| seed = s }
      seed
    end
    assert seeds.all?(Integer)
    assert_equal 4, seeds.uniq.size
    request({messages: [{role: 'user', content: 'Hi'}], seed: 7}, pieces: ['x']) { |_, s, _| seeds << s }
    assert_equal 7, seeds.last
  end
  def test_thinking_off_keeps_the_prompt_header_and_takes_off_defaults
    @server.instance_variable_set(:@reasoning, 'high')
    messages = [{role: 'user', content: 'Hi'}]
    cases = {{chat_template_kwargs: {enable_thinking: false}} => %w[high off],
             {reasoning_effort: 'none'} => %w[high off],
             {reasoning_effort: 'off'} => %w[off off],
             {reasoning_effort: 'minimal'} => %w[low low],
             {chat_template_kwargs: {reasoning_effort: 'xhigh'}} => %w[xhigh xhigh],
             {chat_template_kwargs: {enable_thinking: true}} => %w[high high],
             {} => %w[high high]}
    cases.each do |params, (header, effort)|
      status, _ = request({messages: messages}.merge(params), pieces: ['x']) do |sampling, _, _|
        assert_equal header, sampling.header_effort, params.inspect
        assert_equal effort == 'off' ? [0.7, 1.5] : [1.0, 0.0], [sampling.temperature, sampling.presence_penalty], params.inspect
        prompt = sampling.format_prompt("<|im_start|>user\nHi<|im_end|>\n")
        assert prompt.start_with?("<|im_start|>system\nReasoning effort is set to #{header}.")
        assert prompt.end_with?(effort == 'off' ? '<think></think>' : '<think>')
      end
      assert_equal 200, status
    end
    @server.instance_variable_set(:@stable_header, false)
    request({messages: messages, chat_template_kwargs: {enable_thinking: false}}, pieces: ['x']) do |sampling, _, _|
      assert_equal 'off', sampling.header_effort
    end
    status, _ = request({messages: messages, reasoning_effort: 'huge'}, pieces: ['x'])
    assert_equal 400, status
  end

  def test_a_key_keeps_its_effort_line_for_off_and_for_a_lower_budgeted_effort
    @server.instance_variable_set(:@reasoning, 'high')
    @server.instance_variable_set(:@end_thinking, 1)
    messages = [{role: 'user', content: 'Hi'}]
    header = ->(params) do
      seen = nil
      status, _ = request({messages: messages}.merge(params), pieces: ['x']) { |sampling, _, _| seen = [sampling.header_effort, sampling.temperature] }
      assert_equal 200, status
      seen
    end
    # The key opens at xhigh: thinking off keeps xhigh, not the server's high.
    assert_equal 'xhigh', header.({prompt_cache_key: 'a', reasoning_effort: 'xhigh'})[0]
    assert_equal 'xhigh', header.({prompt_cache_key: 'a', reasoning_effort: 'none'})[0]
    # Low with a budget keeps the line; low's own sampling defaults apply.
    assert_equal ['xhigh', 1.0], header.({prompt_cache_key: 'a', reasoning_effort: 'low', reasoning_budget_tokens: 256})
    # Low without a budget, or a budget of -1, writes its own line.
    assert_equal 'low', header.({prompt_cache_key: 'a', reasoning_effort: 'low'})[0]
    # Now the key's line is low: high is higher, so it writes its own.
    assert_equal 'high', header.({prompt_cache_key: 'a', reasoning_effort: 'high', reasoning_budget_tokens: 256})[0]
    assert_equal 'high', header.({prompt_cache_key: 'b', reasoning_effort: 'high'})[0]
    assert_equal 'low', header.({prompt_cache_key: 'b', reasoning_effort: 'low', reasoning_budget_tokens: -1})[0]
    # Other keys and keyless requests are unaffected.
    assert_equal 'low', header.({prompt_cache_key: 'c', reasoning_effort: 'low', reasoning_budget_tokens: 256})[0]
    assert_equal 'low', header.({reasoning_effort: 'low', reasoning_budget_tokens: 256})[0]
    # --no-stable-header writes every request's own effort.
    @server.instance_variable_set(:@stable_header, false)
    assert_equal 'low', header.({prompt_cache_key: 'a', reasoning_effort: 'low', reasoning_budget_tokens: 256})[0]
  end

  def test_a_keys_looped_conversation_keeps_an_effort_line_of_its_own
    @server.instance_variable_set(:@reasoning, 'high')
    @server.instance_variable_set(:@end_thinking, 1)
    @server.instance_variable_set(:@looped, true)
    @server.instance_variable_set(:@loop_context, 100)
    header = lambda do |**params|
      seen = nil
      status, _ = request({messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: 'a', **params}, pieces: ['x']) { |sampling, _, _| seen = sampling.header_effort }
      assert_equal 200, status
      seen
    end
    assert_equal 'low', header.(reasoning_effort: 'low')
    assert_equal 'xhigh', header.(reasoning_effort: 'xhigh', loop_passes: 3)
    assert_equal 'low', header.(reasoning_effort: 'none')
    assert_equal 'xhigh', header.(reasoning_effort: 'none', loop_passes: 3)
  end

  def test_reasoning_budget_fields_and_reasoning_tokens
    @server.instance_variable_set(:@reasoning, 'high')
    @server.instance_variable_set(:@end_thinking, 1)
    messages = [{role: 'user', content: 'Hi'}]
    status, body = request({messages: messages, reasoning_budget_tokens: 5, reasoning_budget_message: 'Enough.'},
                           pieces: ['a', '</think>', 'b']) do |sampling, _, _|
      assert_equal 5, sampling.instance_variable_get(:@budget)
      assert_equal [11, 12, 1], sampling.instance_variable_get(:@budget_ids)
    end
    assert_equal 200, status
    reply = JSON.parse(body)
    assert_equal 'a', reply.dig('choices', 0, 'message', 'reasoning_content')
    assert_equal 'b', reply.dig('choices', 0, 'message', 'content')
    assert_equal 2, reply.dig('usage', 'completion_tokens_details', 'reasoning_tokens')
    request({messages: messages, thinking_budget_tokens: 0}, pieces: ['x']) do |sampling, _, _|
      assert_equal [0, [1]], [sampling.instance_variable_get(:@budget), sampling.instance_variable_get(:@budget_ids)]
    end
    request({messages: messages, reasoning_budget_tokens: -1}, pieces: ['x']) do |sampling, _, _|
      assert_nil sampling.instance_variable_get(:@budget)
    end
    [{reasoning_budget_tokens: -2}, {reasoning_budget_tokens: 1.5}, {reasoning_budget_tokens: 3, reasoning_budget_message: 7}].each do |bad|
      status, _ = request({messages: messages}.merge(bad), pieces: ['x'])
      assert_equal 400, status, bad.inspect
    end
    assert Citron::Server.budget_ended?(5, {completion_tokens_details: {reasoning_tokens: 9}})
    refute Citron::Server.budget_ended?(5, {completion_tokens_details: {reasoning_tokens: 5}})
    refute Citron::Server.budget_ended?(nil, {completion_tokens_details: {reasoning_tokens: 50}})
  end

  def test_tool_choice_required_named_and_none
    @server.instance_variable_set(:@tool_start, 0)
    @server.instance_variable_set(:@tool_end, 2)
    tools = [{type: 'function', function: {name: 'lookup'}}, {type: 'function', function: {name: 'answer'}}]
    messages = [{role: 'user', content: 'Look it up.'}]
    request({messages: messages, tools: tools, tool_choice: 'required'}, pieces: ['x']) do |sampling, _, _|
      assert_equal [0], sampling.instance_variable_get(:@answer_ids)
    end
    named = {type: 'function', function: {name: 'answer'}}
    status, body = request({messages: messages, tools: tools, tool_choice: named},
                           pieces: ['', "<function=answer>\n</function>", '']) do |sampling, _, _|
      assert_equal [0, 11, 12], sampling.instance_variable_get(:@answer_ids)
    end
    assert_equal 200, status
    assert_equal 'answer', JSON.parse(body).dig('choices', 0, 'message', 'tool_calls', 0, 'function', 'name')
    # none keeps the tools in the prompt and refuses calls instead.
    status, body = request({messages: messages, tools: tools, tool_choice: 'none'},
                           pieces: ['', "<function=answer>\n</function>", '']) do |sampling, _, _|
      assert_equal({0 => true}, sampling.instance_variable_get(:@banned))
    end
    assert_equal 200, status
    assert_nil JSON.parse(body).dig('choices', 0, 'message', 'tool_calls')
    [{tool_choice: 'required'}, {tools: tools, tool_choice: {type: 'function', function: {name: 'absent'}}},
     {tools: tools, tool_choice: 'sometimes'}].each do |bad|
      status, _ = request({messages: messages}.merge(bad), pieces: ['x'])
      assert_equal 400, status, bad.inspect
    end
    chat = Citron::Chat.new(messages.map { |m| m.transform_keys(&:to_s) }, JSON.parse(JSON.generate(tools)), 'none', keep_tools: true)
    assert_includes chat.prompt(Citron::Sampling.new(reasoning: 'high')), '<tools>'
    refute chat.callable?
    refute_includes Citron::Chat.new(messages.map { |m| m.transform_keys(&:to_s) }, JSON.parse(JSON.generate(tools)), 'none')
      .prompt(Citron::Sampling.new(reasoning: 'high')), '<tools>'
  end

  def test_request_log_names_key_effort_and_openings
    _, log = capture_io do
      request({messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: 'run:stage'}, pieces: %w[a])
    end
    assert_match(/\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d{4} citron chatcmpl-/, log)
    assert_includes log, "key #{Digest::SHA256.hexdigest('run:stage')[0, 8]}"
    assert_includes log, 'effort off'
    ids = (1..5000).to_a
    line = @server.send(:request_line, 'x', nil, 0, {prompt_n: 1, prompt_per_second: 0, cache_n: 0, predicted_n: 0,
                                                     predicted_per_second: 0}, Citron::Server::Timings.new, nil, nil, {}, ids)
    assert_match(/opening 2k \h{8} 4k \h{8}\z/, line)
  end

  LOOKUP = {type: 'function', function: {name: 'lookup'}}.freeze

  # The reply made of these pieces, one token each.
  def reasoning_reply(reply, **extra)
    pieces = reply.uniq
    @server.instance_variable_set(:@reasoning, 'high')
    ids = {tool_start: '<tool_call>', tool_end: '</tool_call>', end_thinking: '</think>'}
    ids.each { |name, piece| @server.instance_variable_set(:"@#{name}", pieces.index(piece) || 1000) }
    status, body = request({messages: [{role: 'user', content: 'Hi'}], tools: [LOOKUP]}.merge(extra), pieces: pieces,
                           tokens: reply.map { |piece| pieces.index(piece) })
    assert_equal 200, status, body
    choice = JSON.parse(body).fetch('choices').first
    [choice['message'], choice['finish_reason']]
  end

  def test_a_call_that_ends_the_reasoning_is_a_call
    call = ['<tool_call>', "<function=lookup>\n</function>", '</tool_call>']
    message, reason = reasoning_reply(['Looking. ', *call, "\n", *call])
    assert_equal ['Looking. ', 'tool_calls'], [message['reasoning_content'], reason]
    assert_equal %w[lookup lookup], message['tool_calls'].map { |c| c.dig('function', 'name') }
    assert_nil message['content']
  end

  def test_a_call_the_reasoning_goes_on_from_is_only_text
    text = "<tool_call><function=lookup>\n</function></tool_call>"
    call = ['<tool_call>', "<function=lookup>\n</function>", '</tool_call>']
    message, reason = reasoning_reply([*call, ' or not', '</think>', 'No.'])
    assert_equal ["#{text} or not", 'No.', 'stop', nil], [message['reasoning_content'], message['content'], reason, message['tool_calls']]
    # A mention of the tag alone.
    message, reason = reasoning_reply(['The ', '<tool_call>', ' tag opens a call', '</think>', 'Yes.'])
    assert_equal ['The <tool_call> tag opens a call', 'Yes.', 'stop'],
                 [message['reasoning_content'], message['content'], reason]
    message, = reasoning_reply(['<tool_call>', '<function=', '</think>', 'x'])
    assert_equal ['<tool_call><function=', 'x'], [message['reasoning_content'], message['content']]
  end

  def test_a_held_call_survives_the_end_of_the_reasoning_and_a_broken_call
    call = ['<tool_call>', "<function=lookup>\n</function>", '</tool_call>']
    [[*call, '</think>'], [*call, '</think>', "\n\n"], [*call, '<tool_call>', "<function=lookup>\n"],
     [*call, '<tool_call>', '<function=nope></function>', '</tool_call>']].each do |reply|
      message, reason = reasoning_reply(['x', *reply])
      assert_equal ['lookup'], message['tool_calls']&.map { |c| c.dig('function', 'name') }, reply.inspect
      assert_equal 'tool_calls', reason
      assert message['reasoning_content'].start_with?('x'), reply.inspect
    end
    # A call after </think> is the real one; the one before it was a draft.
    message, = reasoning_reply([*call, '</think>', "\n", *call])
    assert_equal 1, message['tool_calls'].size
    assert_includes message['reasoning_content'], '<function=lookup>'
    message, = reasoning_reply([*call, '</think>', "\n", 'Done.'])
    assert_equal ["\nDone.", nil], [message['content'], message['tool_calls']]
  end

  def test_mixed_schema_types_still_parse
    properties = {files: {type: %w[string array]}, n: {type: %w[string integer]}, s: {type: %w[string integer]}}
    tool = JSON.parse(JSON.generate(type: 'function', function: {name: 'f', parameters: {properties: properties}}))
    chat = Citron::Chat.new([{'role' => 'user', 'content' => 'x'}], [tool], 'auto')
    values = {files: '["a","b"]', n: '5', s: 'true'}
    text = "<function=f>\n#{values.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>"
    assert_equal({'files' => %w[a b], 'n' => 5, 's' => 'true'}, JSON.parse(chat.parse_call(text).dig(:function, :arguments)))
  end

  def test_stop_strings_apply_to_the_answer_only
    message, reason = reasoning_reply(['say END here', '</think>', 'done END not this'], stop: ['END'])
    assert_equal ['say END here', 'done ', 'stop'], [message['reasoning_content'], message['content'], reason]
  end

  def test_null_and_empty_fields_are_accepted
    turns = [{role: 'user', content: 'Hi'},
             {role: 'assistant', content: nil, reasoning_content: nil, tool_calls: nil},
             {role: 'assistant', content: nil, tool_calls: [{type: 'function', function: {name: 'lookup', arguments: ''}}]},
             {role: 'tool', content: 'ok'}]
    nulls = {stream: nil, max_tokens: nil, temperature: nil, top_p: nil, stop: nil, tools: nil, tool_choice: nil,
             stream_options: nil, n: nil, seed: nil, cache_prompt: nil, reasoning_effort: nil}
    status, body = request({messages: turns}.merge(nulls), pieces: ['x'])
    assert_equal 200, status, body
    [0, -1, 100].each do |top_k|
      status, body = request({messages: turns, top_k: top_k}, pieces: ['x']) do |sampling, _, _|
        assert_equal 64, sampling.top_k
      end
      assert_equal 200, status, body
    end
    status, = request({messages: turns, reasoning_effort: 'medium'}, pieces: ['x']) do |sampling, _, _|
      assert_equal 'high', sampling.header_effort
    end
    assert_equal 200, status
  end

  def test_call_arguments_follow_the_schema_types
    properties = {n: {type: 'integer'}, s: {type: %w[string null]}, t: {type: %w[string null]}, x: {type: 'number'},
                  code: {type: 'string'}}
    tool = JSON.parse(JSON.generate(type: 'function', function: {name: 'f', parameters: {properties: properties}}))
    chat = Citron::Chat.new([{'role' => 'user', 'content' => 'x'}], [tool], 'auto')
    values = {n: '4', s: '123', t: 'null', x: '1e999', code: "a </parameter> b\n</parameter> c"}
    text = "<function=f>\n#{values.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>"
    args = JSON.parse(chat.parse_call(text).dig(:function, :arguments))
    assert_equal({'n' => 4, 's' => '123', 't' => nil, 'x' => '1e999', 'code' => "a </parameter> b\n</parameter> c"}, args)
  end

  # Optional parameters come as unions with null from most schema generators.
  def test_call_arguments_follow_the_types_of_a_union
    integer, string, null = %w[integer string null].map { |type| {'type' => type} }
    object, ref = {'type' => 'object'}, {'$ref' => '#/$defs/X'}
    [
      [{'anyOf' => [integer, null]}, {'5' => 5, 'null' => nil, '-1' => -1, 'five' => 'five'}],
      [{'oneOf' => [null, integer]}, {'5' => 5, 'null' => nil}],
      [{'type' => %w[integer null]}, {'5' => 5, 'null' => nil}],
      [{'anyOf' => [{'type' => 'array', 'items' => integer}, object, null]}, {'[1, 2]' => [1, 2], '{"a": 1}' => {'a' => 1}, 'null' => nil}],
      [{'anyOf' => [{'anyOf' => [integer, {'type' => 'boolean'}]}, null]}, {'5' => 5, 'true' => true, 'null' => nil}],
      # A string may be meant: only null, where it is allowed, is no string.
      [{'anyOf' => [string, null]}, {'5' => '5', 'true' => 'true', 'null' => nil, 'nullable' => 'nullable'}],
      [{'anyOf' => [string, integer]}, {'5' => '5', 'null' => 'null'}],
      [{'anyOf' => [ref, null]}, {'{"a": 1}' => '{"a": 1}', '5' => '5', 'null' => nil}],
      [{'anyOf' => [ref, integer]}, {'5' => '5', 'null' => 'null'}],
      # As before: no union, or a type beside it that decides.
      [{'anyOf' => []}, {'5' => '5', 'null' => 'null'}], [{'anyOf' => 5}, {'5' => '5'}], [ref, {'5' => '5', 'null' => 'null'}], [{}, {'null' => 'null'}],
      [{'type' => 'string', 'anyOf' => [integer]}, {'5' => '5'}], [{'type' => %w[string integer]}, {'5' => 5, 'null' => 'null'}]
    ].each do |schema, cases|
      tool = {'type' => 'function', 'function' => {'name' => 'f', 'parameters' => {'properties' => {'v' => schema}}}}
      chat = Citron::Chat.new([{'role' => 'user', 'content' => 'x'}], [tool], 'auto')
      cases.each do |text, value|
        call, result = chat.read_call("<function=f>\n<parameter=v>\n#{text}\n</parameter>\n</function>")
        args = JSON.parse(call.dig(:function, :arguments))
        assert_equal({'v' => value}, args, "#{text} for #{schema}")
        assert_equal text == 'five' ? 'schema_invalid' : 'parsed', result, "#{text} for #{schema}"
      end
    end
  end

  def test_bad_text_and_large_bodies_are_refused_not_failed
    tool = '{"type":"function","function":{"name":"f","description":"\ud800"}}'
    body = %({"messages":[{"role":"user","content":"x"}],"tools":[#{tool}]})
    res = Response.new(200)
    Citron::Vocab.stub(:tokens, [11, 12]) { @server.handle(Request.new('/v1/chat/completions', 'POST', body), res) }
    assert_equal 400, res.status, res.body
    large = Request.new('/v1/chat/completions', 'POST', ' ' * (Citron::Server::MAX_BODY + 1))
    res = Response.new(200)
    @server.handle(large, res)
    assert_equal 413, res.status
  end

  # No output to fail on: the scheduler asks whether the client is still there.
  def test_a_silent_request_is_cancelled_once_its_client_is_gone
    scheduler = Citron::SlotScheduler.new(1)
    paused = 0
    work = ->(pause, _out) do
      2000.times { pause.call; paused += 1; sleep 0.005 }
      :finished
    end
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    assert_raises(Citron::SlotScheduler::Cancelled) { scheduler.run(:c, work, cancelled: -> { paused > 5 }) }
    assert_operator Process.clock_gettime(Process::CLOCK_MONOTONIC) - started, :<, 3
    assert_equal 0, scheduler.processing
  ensure
    scheduler.close
  end
end
