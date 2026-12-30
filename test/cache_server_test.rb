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
