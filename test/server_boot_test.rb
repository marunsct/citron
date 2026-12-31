require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/server_rig'

# The server as a client meets it: started by Server.listen, over HTTP. Only
# the engine is a stand-in, so this pins what goes over the wire.
class ServerBootTest < Minitest::Test
  TOOL = {type: 'function', function: {name: 'lookup', parameters: {type: 'object', properties: {q: {type: 'string'}}}}}.freeze
  CALL = "<tool_call>\n<function=lookup>\n<parameter=q>\nabc\n</parameter>\n</function>\n</tool_call>".freeze

  def test_a_chat_completion_whole_and_streamed
    ServerRig.open(reasoning: 'high') do |rig|
      rig.engine.reply = rig.tokens('Let me see.</think>Hello, wörld.')
      whole = rig.chat('Hi', prompt_cache_key: 'k')
      assert_equal [200, 'application/json'], [whole.code, whole['content-type']]
      reply = whole.json
      assert_equal %w[id model created object choices usage timings], reply.keys
      assert_match(/\Achatcmpl-\h{24}\z/, reply['id'])
      assert_equal %w[rig chat.completion], reply.values_at('model', 'object')
      assert_equal [{'message' => {'role' => 'assistant', 'content' => 'Hello, wörld.', 'reasoning_content' => 'Let me see.'},
                     'index' => 0, 'finish_reason' => 'stop'}], reply['choices']
      request = rig.engine.requests.last
      size = request.reply.size
      assert_equal({'prompt_tokens' => request.ids.size, 'prompt_tokens_details' => {'cached_tokens' => 0}, 'completion_tokens' => size,
                    'total_tokens' => request.ids.size+size, 'completion_tokens_details' => {'reasoning_tokens' => rig.tokens('Let me see.</think>').size}},
                   reply['usage'])
      assert_equal ['k', true, 1, 1], [request.key, request.reuse, request.loops, request.seed]

      stream = rig.chat('Hi', stream: true, stream_options: {include_usage: true})
      assert_equal [200, 'text/event-stream', 'no-cache'], [stream.code, *stream.headers.values_at('content-type', 'cache-control')]
      *events, usage, done = stream.events
      assert_equal '[DONE]', done
      assert_equal [], usage['choices']
      assert_equal size, usage.dig('usage', 'completion_tokens')
      assert_equal ['chat.completion.chunk'], events.map { |e| e['object'] }.uniq
      assert_equal 1, events.map { |e| e['id'] }.uniq.size
      deltas = events.map { |e| e.dig('choices', 0, 'delta') }
      assert_equal({'role' => 'assistant'}, deltas.first)
      assert_equal 'Let me see.', deltas.filter_map { |d| d['reasoning_content'] }.join
      assert_equal 'Hello, wörld.', deltas.filter_map { |d| d['content'] }.join
      assert_equal [nil, 'stop'], events.map { |e| e.dig('choices', 0, 'finish_reason') }.uniq
      assert_equal %w[prompt_n predicted_n queue_ms loop_passes], %w[prompt_n predicted_n queue_ms loop_passes] & events.last['timings'].keys
    end
  end

  def test_tool_calls_whole_and_streamed
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens("Looking.\n#{CALL}")
      choice = rig.chat('Hi', tools: [TOOL]).json['choices'][0]
      assert_equal 'tool_calls', choice['finish_reason']
      call = choice.dig('message', 'tool_calls', 0)
      assert_equal %w[id type function], call.keys
      assert_equal({'name' => 'lookup', 'arguments' => '{"q":"abc"}'}, call['function'])
      events = rig.chat('Hi', tools: [TOOL], stream: true).events
      deltas = events.grep(Hash).filter_map { |e| e.dig('choices', 0, 'delta', 'tool_calls') }
      assert_equal [[0, '{"q":"abc"}']], deltas.flatten.map { |c| [c['index'], c.dig('function', 'arguments')] }
    end
  end

  def test_a_bare_completion
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens('one two three')
      reply = rig.post('/v1/completions', {prompt: 'count', max_tokens: 2}).json
      assert_equal ['text_completion', 'one two', 'length'], [reply['object'], *reply['choices'][0].values_at('text', 'finish_reason')]
      events = rig.post('/v1/completions', {prompt: 'count', stream: true, stop: ' three'}).events
      assert_equal 'one two', events[0...-1].map { |e| e.dig('choices', 0, 'text') }.join
    end
  end

  def test_what_the_server_reports
    ServerRig.open(parallel: 2, context_size: 8192, queue_depth: 3) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      rig.chat('Hi')
      props = rig.get('/props').json
      assert_equal [2, 4096, {'depth' => 3, 'queued' => 0}],
                   [props['total_slots'], props.dig('default_generation_settings', 'n_ctx'), props['queue']]
      assert_equal [{'gpu' => nil, 'state' => 'ready', 'slots' => 2, 'n_ctx' => 4096, 'processing' => 0}], props['replicas']
      build = props.dig('citron', 'build')
      assert_equal RUBY_VERSION, build['ruby']
      assert_kind_of Array, props.dig('citron', 'features')
      assert_match(/\Acitron: commit #{build['commit'] || 'unknown'}/, rig.log)
      assert_equal [[0, false, 4096], [1, false, 4096]], rig.get('/slots').json.map { |s| s.values_at('id', 'is_processing', 'n_ctx') }
      assert_equal({'status' => 'ok', 'gpus' => [{'state' => 'ready'}]}, rig.get('/health').json)
      assert_equal 'rig', rig.get('/v1/models').json.dig('data', 0, 'id')
      metrics = rig.get('/metrics')
      assert_match %r{\Atext/plain}, metrics['content-type']
      ['citron_slots{state="idle"} 2', 'citron_queued_requests 0'].each { |line| assert_includes metrics.body, "#{line}\n" }
      assert_includes metrics.body, 'citron_gpu_phase_seconds_total{thread="citron-gpu"'
      stats = rig.get('/stats').json
      assert_equal [1, 1], [stats['logged'], stats.dig('summary', 'ok')]
      assert_equal 200, rig.get('/dashboard').code
      assert_equal 404, rig.get('/v1/nothing').code
      assert_equal 405, rig.get('/v1/chat/completions').code
    end
  end

  def test_the_media_type_is_read_in_any_case
    ServerRig.open do |rig|
      body = {messages: [{role: 'user', content: 'Hi'}]}
      ['Application/JSON; charset=UTF-8', 'application/json ;charset=utf-8'].each do |type|
        assert_equal 200, rig.post('/v1/chat/completions', body, 'Content-Type' => type).code, type
      end
      assert_equal 415, rig.post('/v1/chat/completions', body, 'Content-Type' => 'text/plain').code
    end
  end

  def test_props_say_whether_images_are_accepted
    ServerRig.open do |rig|
      assert_equal false, rig.get('/props').json.dig('modalities', 'vision')
      rig.app.instance_variable_set(:@images, Struct.new(:close).new)
      assert_equal true, rig.get('/props').json.dig('modalities', 'vision')
    end
  end

  def test_a_full_queue_is_refused_while_others_run_and_wait
    ServerRig.open(queue_depth: 1) do |rig|
      rig.engine.hold
      rig.engine.reply = rig.tokens('Hello.')
      clients = [Thread.new { rig.chat('one') }]
      rig.wait_until { rig.engine.requests.size == 1 }
      clients << Thread.new { rig.chat('two', stream: true, return_progress: true) }
      rig.wait_until { rig.get('/props').json.dig('queue', 'queued') == 1 }
      full = rig.chat('three')
      assert_equal [503, '1', 'queue_full', 'server_error'], [full.code, full['retry-after'], *full.error.values_at('code', 'type')]
      rig.engine.release
      one, two = clients.map(&:value)
      assert_equal [200, 200], [one.code, two.code]
      assert_equal [0], two.events.grep(Hash).filter_map { |e| e['queue_position'] }
      assert_equal 200, rig.chat('four').code
    end
  end

  def test_a_client_that_hangs_up_frees_its_slot
    ServerRig.open do |rig|
      rig.engine.hold
      # One that streams and one that waits in silence.
      [true, false].each_with_index do |stream, i|
        socket = rig.socket('/v1/completions', {prompt: 'Hi', stream: stream})
        rig.wait_until { rig.engine.requests.size == i+1 }
        socket.close
        rig.wait_until { rig.engine.stats[:cancelled] == i+1 }
      end
      rig.wait_until { rig.app.request_log.size == 2 }
      assert_equal %w[cancelled cancelled], rig.app.request_log.records(type: 'request').map { |r| r['status'] }
      rig.engine.release
      assert_equal 200, rig.chat.code
    end
  end

  def test_sigterm_drains_the_server
    ServerRig.open(parallel: 1, shutdown_grace: 0.2) do |rig|
      rig.engine.hold
      running = Thread.new { rig.chat('one', stream: true) }
      rig.wait_until { rig.engine.requests.size == 1 }
      queued = Thread.new { rig.chat('two') }
      rig.wait_until { rig.get('/props').json.dig('queue', 'queued') == 1 }
      previous = trap('TERM') { rig.stop }
      begin
        Process.kill('TERM', Process.pid)
        assert rig.stopped?, 'the server did not stop'
      ensure
        trap('TERM', previous || 'DEFAULT')
      end
      assert_equal [503, 'shutting_down'], [queued.value.code, queued.value.error['code']]
      *, error, done = running.value.events
      assert_equal ['shutting_down', '[DONE]'], [error.dig('error', 'code'), done]
      assert rig.engine.closed?
      assert_match(/cancelled 1 requests/, rig.log)
      assert_raises(SystemCallError) { rig.get('/health') }
    end
  end

  def test_a_failure_of_the_engine_is_answered_and_logged
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens('one two three four')
      rig.engine.fail(ArgumentError.new('missing checkpoint at 4096'))
      whole = rig.chat
      assert_equal [500, 'Inference failed', 'server_error'], [whole.code, *whole.error.values_at('message', 'type')]
      rig.engine.fail(Citron::GpuError.new('Vulkan returned -4'), after: 2)
      *, error, done = rig.chat(stream: true).events
      assert_equal ['Inference failed', '[DONE]'], [error.dig('error', 'message'), done]
      assert_match(/missing checkpoint at 4096.*Vulkan returned -4/m, rig.log)
      assert_equal 200, rig.chat.code
    end
  end

  def test_several_gpus_load_in_turn_and_one_that_fails_is_left_out
    setup = ->(engine) { engine.fail_load = Citron::GpuError.new('GPU memory is full') if engine.gpu == 2 }
    ServerRig.open(gpu_index: [1, 2, 3], setup: setup) do |rig|
      rig.wait_until { rig.get('/props').json['replicas'].none? { |r| r['state'] == 'loading' } }
      assert_equal [[1, 'ready'], [2, 'failed'], [3, 'ready']], rig.get('/props').json['replicas'].map { |r| r.values_at('gpu', 'state') }
      rig.engines.each { |engine| engine.reply = rig.tokens('Hello.'); engine.hold }
      clients = Array.new(2) { Thread.new { rig.chat } }
      rig.wait_until { rig.engines.map { |engine| engine.requests.size } == [1, 0, 1] }
      rig.engines.each(&:release)
      assert_equal [1, 3], clients.map { |c| c.value.json.dig('timings', 'gpu') }.sort
    end
  end

  def test_the_api_works_without_the_chat_ui
    Citron::Server.stub(:ui_dir, nil) do
      ServerRig.open do |rig|
        assert_match(/chat UI is not built/, rig.log)
        assert_equal [404, 'Unknown endpoint'], [rig.get('/').code, rig.get('/').error['message']]
        assert_equal 200, rig.chat.code
      end
    end
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, 'index.html'), 'chat')
      Citron::Server.stub(:ui_dir, dir) do
        ServerRig.open do |rig|
          assert_match(%r{chat UI at http://127.0.0.1:#{rig.port}/}, rig.log)
          assert_equal 'chat', rig.get('/').body
          assert_equal 200, rig.chat.code
        end
      end
    end
  end

  def test_the_command_lines_engine_options_reach_the_prompt_cache
    seen = nil
    built = Class.new(FakeEngine)
    make = ->(_model, _vocab, capacity, **options) { seen = [capacity, options]; built.new }
    Citron::Generation.stub(:validate_model, nil) do
      Citron::PromptCache.stub(:new, make) do
        ServerRig.quietly do
          Citron::Server.new(ServerRig::VOCAB, context_size: 8192, parallel: 2, pin_prefixes: 8, stable_prefill: 512,
                             batch_speculate: true, cache_sessions: 16, hold_openings: 20.0).close
        end
      end
    end
    capacity, options = seen
    assert_equal [4096, 2, 8, 512, true, 16, 20.0], [capacity, *options.values_at(:slots, :pins, :stable, :batch_speculate, :sessions, :hold)]
    assert_nil options[:prefill_turn]
  end

  # Without a drafter, this model's prompts are read 768 tokens at a time.
  def test_a_prefill_turn_that_would_change_the_pieces_of_a_prompt_is_refused
    start = lambda do |turn|
      Citron::Server.new(ServerRig::VOCAB, context_size: 65_536, parallel: 2, prefill_turn: turn).tap do |server|
        assert_equal turn, server.replicas.first.cache.instance_variable_get(:@prefill_turn)
      end.close
    end
    Citron::Generation.stub(:validate_model, nil) do
      ServerRig.quietly do
        start.call(3072)
        e = assert_raises(ArgumentError) { start.call(4096) }
        assert_match(/prefill-turn must be a multiple of 768/, e.message)
      end
    end
  end
end
