require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/fake_gpu'
require_relative 'support/server_rig'

# The prompt cache as a client meets it: the real server, scheduler, chat
# template and cache, over a stand-in GPU.
class CacheServerTest < Minitest::Test
  include FakeGpu

  TOOLS = %w[search edit].map { |name| {type: 'function', function: {name: name, parameters: {type: 'object', properties: {}}}} }.freeze

  # cache: options of PromptCache; the others are ServerRig's.
  def serve(cache: {}, gpu_index: nil, **options)
    gpus = Array(gpu_index).size.clamp(1..)
    targets = []
    lock = Mutex.new
    open = lambda do |*, slots:, **, &ready|
      ready.call(Target.new(slots).tap { |target| lock.synchronize { targets << target } })
    end
    engine = lambda do |_index, _gpu, capacity, slots|
      Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: 8*gpus, store: @store, **cache)
    end
    @store = fake_store
    Citron::Qwen4Verifier.stub(:open, open) do
      ServerRig.open(engine: engine, gpu_index: gpu_index, context_size: 80_000, parallel: 2, **options) do |rig|
        # The caches hold on to fake_store, which no host memory limits.
        rig.app.instance_variable_get(:@store).close
        rig.app.instance_variable_set(:@store, @store)
        rig.engines.each { |cache| cache.instance_variable_set(:@vocab, rig.app.instance_variable_get(:@vocab)) }
        yield rig, targets, @store
      end
    end
  end

  def words(tag, n) = Array.new(n) { |i| "#{tag}#{i}" }.join(' ')

  # Read a prompt and stop there.
  def read(rig, messages, key: 'K', **body)
    reply = rig.chat(messages: messages, prompt_cache_key: key, n_predict: 0, **body)
    assert_equal 200, reply.code, reply.body
    reply.json['timings']
  end

  def msg(role, content, **more) = {role: role, content: content, **more}

  def test_a_miss_names_the_message_that_changed
    call = {id: 'c1', type: 'function', function: {name: 'search', arguments: '{"q":"x"}'}}
    talk = [msg('system', words('rule', 300)), msg('user', words('task', 300)), msg('assistant', '', tool_calls: [call]),
            msg('tool', words('result', 300), tool_call_id: 'c1'), msg('user', words('more', 300))]
    changed = ->(i, **fields) { talk.dup.tap { |list| list[i] = list[i].merge(fields) } }
    cases = [
      [talk, {}, 'none', nil],
      [changed.(0, content: words('rule', 200)), {}, 'system_changed', {'index'=>1, 'of'=>6, 'role'=>'system'}],
      [changed.(1, content: words('task', 299)), {}, 'earlier_text_changed', {'index'=>2, 'of'=>6, 'role'=>'user'}],
      [changed.(2, tool_calls: [call.merge(function: {name: 'edit', arguments: '{}'})]), {}, 'earlier_text_changed',
       {'index'=>3, 'of'=>6, 'role'=>'assistant', 'tool'=>'edit'}],
      [changed.(3, content: words('result', 100)), {}, 'earlier_text_changed', {'index'=>4, 'of'=>6, 'role'=>'tool', 'tool'=>'search'}],
      [talk, {tools: TOOLS.first(1)}, 'tools_changed', {'index'=>0, 'of'=>6, 'role'=>'tools'}],
      [talk, {reasoning_effort: 'low'}, 'effort_changed', {'index'=>0, 'of'=>6, 'role'=>'header'}]
    ]
    serve do |rig, _, store|
      cases.each_with_index do |(messages, extra, cause, part), i|
        read(rig, talk, key: "K#{i}", tools: TOOLS)
        timings = read(rig, messages, key: "K#{i}", tools: TOOLS, **extra)
        assert_equal [cause, part], timings.values_at('cache_cause', 'cache_part'), "case #{i}"
        record = rig.app.request_log.records.last
        assert_equal [cause, part].compact, record.values_at('cache_cause', 'cache_part').compact
        assert_equal timings['cache_lost_tokens'], record['cache_lost_tokens']
        assert_operator timings['cache_lost_tokens'], :>, 300 unless part.nil?
      end
      assert_operator store.stats.to_h[:lost_tokens]['tools_changed'], :>, 0
      assert_includes rig.get('/metrics').body, 'citron_prompt_cache_lost_tokens_total{cause="tools_changed"} '
      assert_equal store.stats.to_h[:evictions], rig.app.snapshot[:evictions]
    end
  end

  # A count of conversations that binds long before the bytes do is said so.
  def test_the_session_limit_and_the_byte_limit
    limit = lambda do |**options|
      ServerRig.open(**options) do |rig|
        store = rig.app.instance_variable_get(:@store)
        gpus = Array(options[:gpu_index]).size.clamp(1..)
        sessions = rig.app.parked_sessions(options.fetch(:cache_sessions, 4), gpus, store.limit/1024**2)
        [sessions, rig.log.lines.grep(/--cache-sessions/).first(1).join]
      end
    end
    assert_equal [4, ''], limit.()
    # Nobody asked for the size, so there is nothing to change.
    assert_equal [8, ''], limit.(gpu_index: [1, 2])
    assert_equal [32, ''], limit.(gpu_index: [1, 2], cache_sessions: 16, cache_ram: 40_960)
    sessions, line = limit.(gpu_index: [1, 2], cache_sessions: 4, cache_ram: 40_960)
    assert_equal 8, sessions
    assert_match(/--cache-sessions 4 keeps at most 8 conversations, about 8 of the 40 GiB/, line)
    assert_equal [161, ''], limit.(gpu_index: [1, 2], cache_sessions: :auto, cache_ram: 40_960)
  end

  def test_the_command_line_checks_the_session_limit
    run = ->(*args) { IO.popen([RbConfig.ruby, File.expand_path('../bin/citron', __dir__), '--listen', '1', *args], err: [:child, :out], &:read).lines.first }
    assert_match(/cache-sessions must be positive or auto/, run.('--cache-sessions', '0'))
    assert_match(/cache-sessions must be positive or auto/, run.('--cache-sessions', 'some'))
    options = %w[--cache-sessions auto --no-protect-siblings --cache-park-thin --cache-explain-text]
    assert_match(/missing required option: --model/, run.(*options))
    assert_match(/missing required option: --model/, run.('--cache-sessions', '16'))
  end

  # What a replay of the log needs to try other cache settings on it.
  def test_the_request_log_can_be_replayed
    serve do |rig, _, _|
      talk = [msg('system', words('rule', 1200)), msg('user', words('task', 300))]
      read(rig, talk)
      read(rig, talk.first(1)+[msg('user', 'Something else.')])
      first, second = rig.app.request_log.records
      assert_equal %w[2k 4k], first['openings'].keys
      assert_equal first['openings'], second['openings']
      first['openings'].each_value { |hash| assert_match(/\A\h{8}\z/, hash) }
      assert_includes rig.log, "opening 2k #{first['openings']['2k']} 4k #{first['openings']['4k']}"
      assert_operator first['tokenize_ms'], :>, 0
      assert_nil first['history_tokens']
      assert_equal first['prompt_tokens'], second['history_tokens']
      assert_equal second['history_tokens']-second['cache_diverged_at'], second['discarded_tokens']
      # One whose client went away is logged with its openings too.
      entry = {id: 'r', timings: Citron::Timings.new, openings: {'2k'=>'ab'}, tokenize_ms: 1.5, started: Time.now.to_f}
      rig.app.send(:untrack, entry, Citron::Scheduler::Cancelled.new)
      assert_equal [{'2k'=>'ab'}, 1.5], rig.app.request_log.records.last.values_at('openings', 'tokenize_ms')
    end
  end

  def test_a_client_releases_a_key
    serve do |rig, _, store|
      assert_includes rig.get('/props').json.dig('citron', 'features'), 'cache_release'
      4.times { |i| read(rig, [msg('user', words("k#{i}", 300))], key: "K#{i}") }
      assert_equal %w[K0 K1], store.entries.map(&:key)
      held = store.entries.first.bytes
      reply = rig.post('/v1/cache/release', {prompt_cache_key: 'K0'})
      assert_equal [200, {'released'=>1, 'bytes'=>held}], [reply.code, reply.json]
      assert_equal %w[K1], store.entries.map(&:key)
      assert_equal({'released'=>0, 'bytes'=>0}, rig.post('/v1/cache/release', {prompt_cache_key: 'K0'}).json)
      assert_equal({'released'=>1}, rig.post('/v1/cache/release', {}, 'x-conversation-id'=>'K1').json.slice('released'))
      assert_includes rig.get('/metrics').body, "citron_prompt_cache_releases_total 3\n"

      assert_equal 405, rig.get('/v1/cache/release').code
      assert_equal 415, rig.post('/v1/cache/release', '{}', 'Content-Type'=>'text/plain').code
      [{}, {prompt_cache_key: 7}, {prompt_cache_key: ''}, [1]].each do |body|
        reply = rig.post('/v1/cache/release', body)
        assert_equal [400, 'invalid_request'], [reply.code, reply.error['code']]
      end
    end
  end

  # Pinned: everything before the turn that the model is to write.
  def test_a_client_pins_what_its_agents_will_share
    shared = [msg('system', words('rule', 2000)), msg('user', words('context', 400))]
    serve(cache: {pins: 2}) do |rig, _, store|
      assert_includes rig.get('/props').json.dig('citron', 'features'), 'cache_pin'
      asked = {messages: shared, tools: TOOLS, citron: {cache_pin: true}}
      [{n_predict: 0}, {max_tokens: 0}, {max_completion_tokens: 0}].each do |limit|
        reply = rig.chat(prompt_cache_key: 'warm', **asked, **limit)
        assert_equal 200, reply.code, reply.body
        assert_equal 0, reply.json.dig('usage', 'completion_tokens')
        pinned = reply.json.dig('timings', 'cache_pinned_tokens')
        assert_equal [pinned], store.pins.map { |pin| pin.tokens.size }
        assert_operator pinned, :>, 5000
      end
      pinned = store.pins.first.tokens.size
      timings = read(rig, shared+[msg('user', 'Your part: tests.')], key: 'agent', tools: TOOLS)
      assert_equal ['pin', pinned, nil], timings.values_at('cache_path', 'cache_n', 'cache_pinned_tokens')
      # A bare prompt is pinned whole, but for the token a reply starts from.
      reply = rig.post('/v1/completions', {prompt: words('bare', 3000), n_predict: 0, citron: {cache_pin: true}})
      assert_equal store.pins.last.tokens.size, reply.json.dig('timings', 'cache_pinned_tokens')

      {'citron.cache_pin'=>[*[0, -5, 1.5, '8', [], {}].map { |pin| {citron: {cache_pin: pin}, n_predict: 0} },
                            {citron: {cache_pin: true}}, {citron: {cache_pin: true}, max_tokens: 5}, {citron: {cache_pin: 4000}}],
       'citron'=>[{citron: 'pin', n_predict: 0}], nil=>[{max_tokens: 0}, {citron: {cache_pin: false}, max_tokens: 0}]}.each do |param, bodies|
        bodies.each do |body|
          reply = rig.chat(**body)
          assert_equal [400, param], [reply.code, reply.error['param']], body.inspect
        end
      end
      # Fields of citron that this server does not know, and a pin not asked for.
      assert_equal 200, rig.chat(n_predict: 0, citron: {other: 1}).code
    end
    serve { |rig,| assert_equal 0, rig.chat(n_predict: 0, citron: {cache_pin: true}).json.dig('timings', 'cache_pinned_tokens') }
  end

  # The agents' prompts part inside the message that opens them, where a pin of
  # whole messages would serve none.
  def test_a_client_pins_so_many_tokens_of_a_message
    documents = words('document', 3000)
    agent = ->(task) { [msg('system', 'Rules.'), msg('user', "#{documents}\n#{task}")] }
    [nil, 2048].each do |grid|
      serve(cache: {pins: 2, stable: grid}) do |rig, targets,|
        assert_includes rig.get('/props').json.dig('citron', 'features'), 'cache_pin_tokens'
        prompt = rig.post('/apply-template', {messages: agent.('First.'), tools: TOOLS}).json['prompt']
        shared = rig.post('/tokenize', {content: prompt[0, prompt.index(documents)+documents.size]}).json['tokens'].size-1
        pin = lambda do |asked|
          rig.chat(messages: agent.('First.'), tools: TOOLS, n_predict: 0, citron: {cache_pin: asked}).json.dig('timings', 'cache_pinned_tokens')
        end
        at = grid ? shared/grid*grid : shared
        assert_equal at, pin.(shared)
        # No more of the prompt was read than is pinned.
        assert_equal at, targets.sum(&:prefilled)
        assert_equal ['pin', at], read(rig, agent.('Second.'), key: 'second', tools: TOOLS).values_at('cache_path', 'cache_n')
        # Too few to be worth a pin, and more than there are.
        before = targets.sum(&:prefilled)
        assert_equal 0, pin.(1000)
        assert_operator targets.sum(&:prefilled)-before, :<=, 1000
        assert_equal pin.(true), pin.(1_000_000)
      end
    end
  end

  # Agents that start at once, with nothing pinned for them (--hold-openings).
  def test_a_fan_out_reads_its_opening_once
    shared = [msg('system', words('rule', 2000)), msg('user', words('context', 400))]
    serve(cache: {pins: 2, stable: 2048, hold: 30}, parallel: 4) do |rig, targets,|
      # A GPU takes its time.
      read(rig, [msg('user', 'Hi')], key: 'first')
      targets.first.define_singleton_method(:prefill) { |ids, &block| sleep(0.05).then { super(ids, &block) } }
      before = targets.first.prefilled
      timings = Array.new(4) { |i| Thread.new { read(rig, shared+[msg('user', "Part #{i}.")], key: "agent#{i}") } }.map(&:value)
      waited, reading = timings.partition { |t| t['cache_held_ms'] }
      assert_equal [3, ['pin'], 0], [waited.size, waited.map { |t| t['cache_path'] }.uniq, reading.first['cache_n']]
      pinned = waited.first['cache_n']
      assert_operator pinned, :>=, 6144
      assert_operator targets.first.prefilled-before, :<, pinned+4*2100
      assert_includes rig.get('/metrics').body, "citron_prompt_cache_opening_holds_total 3\n"
      assert_equal 3, rig.app.request_log.records.count { |record| record['cache_held_ms'].to_i.positive? }
    end
  end

  # A request that loses its GPU runs again on the other one: there it reads
  # and pins the same opening, and its one record is that of the second run.
  def test_a_pin_and_a_miss_survive_a_failing_gpu
    shared = [msg('system', words('rule', 2000)), msg('user', words('context', 400))]
    serve(cache: {pins: 2}, gpu_index: [1, 2]) do |rig, targets, store|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      read(rig, shared.first(1)+[msg('user', 'Before.')], key: 'warm')
      targets.first.define_singleton_method(:prefill) { |_| raise Citron::GpuError, 'Vulkan returned -4' }
      asked = {messages: shared, prompt_cache_key: 'warm', n_predict: 0}
      first, second = rig.chat(**asked, citron: {cache_pin: true}), rig.chat(**asked, messages: shared+[msg('user', 'More.')])
      assert_equal [200, 200], [first.code, second.code]
      pinned = first.json.dig('timings', 'cache_pinned_tokens')
      assert_operator pinned, :>, 5000
      assert_includes store.pins.map { |pin| pin.tokens.size }, pinned
      _, ran, after = records = rig.app.request_log.records
      assert_equal 3, records.size
      assert_equal ['ok', 'gpu_failure', 'new_key', 'GPU 2'], ran.values_at('status', 'requeued', 'cache_cause', 'gpu')
      assert_equal first.json['timings'].values_at('cache_n', 'prompt_n', 'cache_lost_tokens'), ran.values_at('cached_tokens', 'prefill_tokens', 'cache_lost_tokens')
      # The pin is nobody's: the key's own next request learns what became of
      # its history, which the pin made up for.
      assert_equal [0, 'evicted', 0], [ran['cache_lost_tokens'], *after.values_at('cache_cause', 'cache_lost_tokens')]
      assert_equal %w[2k 4k 8k], ran['openings'].keys
      assert_equal ['ok', nil, pinned], after.values_at('status', 'requeued', 'cached_tokens')
    end
  end

  def test_the_text_around_a_miss_is_for_this_machine_only
    path = '/stats/misses/text'
    serve { |rig,| assert_equal 404, rig.get(path).code }
    serve do |rig, _, store|
      store.stats.texts = Citron::CacheMiss::Texts.new
      read(rig, [msg('system', words('rule', 300)), msg('user', 'Name the old color.')])
      read(rig, [msg('system', words('rule', 300)), msg('user', 'Name the new color.')])
      reply = rig.get(path)
      miss, = reply.json
      assert_equal ['earlier_text_changed', {'index'=>2, 'of'=>3, 'role'=>'user'}], miss.values_at('cache_cause', 'cache_part')
      assert_match(/rule299<\|im_end\|>\n<\|im_start\|>user\nName the\z/, miss['before'])
      assert miss['old'].start_with?(' old color.')
      assert miss['new'].start_with?(' new color.')
      assert_equal Digest::SHA256.hexdigest('K')[0, 8], miss['key']
      refute_includes JSON.generate(rig.app.request_log.records), 'color'
      refute_includes rig.log, 'color'
      [{'Host'=>'evil.example'}, {'X-Forwarded-For'=>'10.0.0.9'}, {'Forwarded'=>'for=10.0.0.9'}].each do |headers|
        assert_equal 403, rig.get(path, headers).code, headers.inspect
      end
      assert_equal 200, rig.get(path, 'Host'=>"localhost:#{rig.port}").code
      far = Struct.new(:peeraddr) { def [](name) = name == 'host' ? 'localhost' : nil }.new(['AF_INET', 1, 'h', '192.168.1.5'])
      refute rig.app.send(:local?, far)
    end
  end

  # The next turn, with the reply as the server gave it and in another form.
  def test_a_reply_sent_back_differently_is_told_from_a_changed_prompt
    serve do |rig, targets, _|
      talk = [msg('user', words('task', 300))]
      read(rig, [msg('user', 'warm up')], key: 'W')
      eos = 151_645
      targets.each { |target| target.script = [*rig.tokens('All done here.'), eos] }
      reply = rig.chat(messages: talk, prompt_cache_key: 'K').json.dig('choices', 0, 'message', 'content')
      assert_equal 'All done here.', reply
      later = [msg('user', 'Go on.')]
      again = read(rig, talk+[msg('assistant', 'Done.')]+later)
      assert_equal ['reply_resent_differently', {'index'=>2, 'of'=>4, 'role'=>'assistant'}], again.values_at('cache_cause', 'cache_part')
      assert_equal 'none', read(rig, talk+[msg('assistant', 'Done.')]+later+[msg('assistant', 'Ok.')])['cache_cause']
    end
  end
end
