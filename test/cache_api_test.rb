require 'minitest/autorun'
require 'tmpdir'
require_relative 'support/fake_gpu'
require_relative '../lib/citron/server'

# What a client may tell the prompt cache: the real server, scheduler, chat
# template and cache, over a stand-in GPU and vocabulary.
class CacheApiTest < Minitest::Test
  include FakeGpu

  Request = Struct.new(:path, :request_method, :body, :headers) do
    def [](name) = headers[name]
    def query = {}
  end
  Response = Struct.new(:status, :body) do
    def []=(name, value)
      (@headers ||= {})[name] = value
    end
    def json = JSON.parse(body)
  end
  START = 151_644
  TOOLS = [{type: 'function', function: {name: 'search', parameters: {type: 'object', properties: {}}}}].freeze

  # One token for each word, and each its own.
  def tokenize(text) = text.scan(/\S+\s*|\s+/).map { |word| (@words ||= {})[word] ||= @words.size + 1 }

  def serve(slots: 2, **options)
    fake_cache(slots: slots, sessions: 8, **options) do |cache, gpu|
      @server = Citron::Server.allocate
      model = Struct.new(:path, :metadata).new('m.gguf', {})
      {model: model, name: 'm', capacity: 80_000, reasoning: 'off', seed: 1, sampling_options: {}, quantum: 32, cache: cache,
       defaults: Citron::Sampling.new(reasoning: 'off'), scheduler: Citron::Scheduler.new(slots: slots),
       slot_scheduler: Citron::SlotScheduler.new(slots), specials: [[START, '<|im_start|>', false], [START+1, '<|im_end|>', false]]}.each do |name, value|
        @server.instance_variable_set(:"@#{name}", value)
      end
      @server.stub(:warn, nil) do
        Citron::Vocab.stub(:tokens, ->(_, text, *) { tokenize(text) }) { Citron::Vocab.stub(:piece, 'x') { yield cache, gpu } }
      end
    ensure
      @server.instance_variable_get(:@slot_scheduler).close
    end
  end

  def call(path, body = nil, method: body ? 'POST' : 'GET', **headers)
    res = Response.new(200)
    headers = {'content-type'=>'application/json'}.merge(headers.transform_keys { |name| name.to_s.tr('_', '-') })
    @server.handle(Request.new(path, method, body.is_a?(String) ? body : JSON.generate(body), headers), res)
    res
  end

  def chat(messages, **body) = call('/v1/chat/completions', {messages: messages, **body})
  # Read a prompt and stop there.
  def read(messages, key, **body) = chat(messages, prompt_cache_key: key, n_predict: 0, **body).json.fetch('timings')
  def words(tag, n) = Array.new(n) { |i| "#{tag}#{i}" }.join(' ')
  def msg(role, content) = {role: role, content: content}

  def test_clients_can_look_up_what_the_server_does
    serve { assert_equal %w[cache_release cache_pin cache_pin_tokens], call('/props').json.dig('citron', 'features') }
  end

  def test_a_client_releases_a_key
    serve do |cache, _|
      4.times { |i| read([msg('user', words("k#{i}", 300))], "K#{i}") }
      assert_equal %w[K0 K1], parked(cache).map(&:key)
      held = parked(cache).first.bytes
      reply = call('/v1/cache/release', {prompt_cache_key: 'K0'})
      assert_equal [200, {'released'=>1, 'bytes'=>held}], [reply.status, reply.json]
      assert_equal %w[K1], parked(cache).map(&:key)
      assert_equal({'released'=>0, 'bytes'=>0}, call('/v1/cache/release', {prompt_cache_key: 'K0'}).json)
      assert_equal 1, call('/v1/cache/release', {}, x_conversation_id: 'K1').json['released']
      assert_includes call('/metrics').body, "citron_prompt_cache_releases_total 3\n"

      assert_equal 405, call('/v1/cache/release').status
      assert_equal 415, call('/v1/cache/release', '{}', content_type: 'text/plain').status
      [{}, {prompt_cache_key: 7}, {prompt_cache_key: ''}, [1]].each do |body|
        assert_equal 400, call('/v1/cache/release', body).status, body.inspect
      end
    end
  end

  # Pinned: everything before the turn that the model is to write.
  def test_a_client_pins_what_its_agents_will_share
    shared = [msg('system', words('rule', 2000)), msg('user', words('context', 400))]
    serve(pins: 2) do |cache, _|
      asked = {tools: TOOLS, prompt_cache_key: 'warm', citron: {cache_pin: true}}
      pinned = [{n_predict: 0}, {max_tokens: 0}, {max_completion_tokens: 0}].map do |limit|
        reply = chat(shared, **asked, **limit)
        assert_equal 200, reply.status, reply.body
        assert_equal 0, reply.json.dig('usage', 'completion_tokens')
        reply.json.dig('timings', 'cache_pinned_tokens')
      end.uniq
      assert_equal pinned, pin_sizes(cache)
      assert_operator pinned[0], :>, 2400
      timings = read(shared+[msg('user', 'Your part: tests.')], 'agent', tools: TOOLS)
      assert_equal ['pin', pinned[0], nil], timings.values_at('cache_path', 'cache_n', 'cache_pinned_tokens')
      # A bare prompt is pinned whole, but for the token a reply starts from.
      reply = call('/v1/completions', {prompt: words('bare', 3000), n_predict: 0, citron: {cache_pin: true}})
      assert_equal 2999, reply.json.dig('timings', 'cache_pinned_tokens')

      [*[0, -5, 1.5, '8', [], {}, nil].map { |pin| {citron: {cache_pin: pin}, n_predict: 0} }, {citron: {cache_pin: true}},
       {citron: {cache_pin: true}, max_tokens: 5}, {citron: {cache_pin: 4000}}, {citron: 'pin', n_predict: 0}, {max_tokens: 0},
       {citron: {cache_pin: false}, max_tokens: 0}].each { |body| assert_equal 400, chat(shared, **body).status, body.inspect }
      # Fields of citron that this server does not know, and a pin not asked for.
      assert_equal 200, chat(shared, n_predict: 0, citron: {other: 1}).status
    end
    serve { assert_equal 0, chat(shared, n_predict: 0, citron: {cache_pin: true}).json.dig('timings', 'cache_pinned_tokens') }
  end

  # The agents' prompts part inside the message that opens them, where a pin of
  # whole messages would serve none.
  def test_a_client_pins_so_many_tokens_of_a_message
    agent = ->(task) { [msg('system', 'Rules.'), msg('user', "#{words('document', 5000)} #{task}")] }
    [[nil, 5000], [2048, 4096]].each do |grid, at|
      serve(pins: 2, stable: grid) do |_, gpu|
        pin = ->(asked) { chat(agent.('First.'), n_predict: 0, citron: {cache_pin: asked}).json.dig('timings', 'cache_pinned_tokens') }
        assert_equal at, pin.(5000)
        # No more of the prompt was read than is pinned.
        assert_equal at, gpu.prefilled
        assert_equal ['pin', at], read(agent.('Second.'), 'second').values_at('cache_path', 'cache_n')
        # Too few to be worth a pin, and more than there are.
        before = gpu.prefilled
        assert_equal 0, pin.(1000)
        assert_operator gpu.prefilled-before, :<=, 1000
        assert_equal pin.(true), pin.(1_000_000)
      end
    end
  end

  # Agents that start at once, with nothing pinned for them (--hold-openings),
  # while another request writes a long reply.
  def test_a_fan_out_reads_its_opening_once
    shared = [msg('system', words('rule', 7000)), msg('user', words('context', 400))]
    serve(slots: 5, pins: 2, stable: 2048, hold: 30) do |_, gpu|
      # A GPU takes its time.
      %i[prefill step].each { |name| gpu.define_singleton_method(name) { |ids, &block| sleep(name == :step ? 0.001 : 0.05).then { super(ids, &block) } } }
      long = Thread.new { chat([msg('user', 'Hi')], prompt_cache_key: 'long', max_tokens: 400).json['usage']['completion_tokens'] }
      sleep 0.05
      timings = Array.new(4) { |i| Thread.new { read(shared+[msg('user', "Part #{i}.")], "agent#{i}") } }.map(&:value)
      assert_equal 400, long.value
      waited, reading = timings.partition { |t| t['cache_held_ms'] }
      assert_equal [3, ['pin'], 0], [waited.size, waited.map { |t| t['cache_path'] }.uniq, reading.first['cache_n']]
      assert_equal 6144, waited.first['cache_n']
      assert_operator gpu.prefilled, :<, 6144+4*2100
      assert_includes call('/metrics').body, "citron_prompt_cache_opening_holds_total 3\n"
      assert_equal 3, @server.request_log.records.count { |record| (record['cache_held_ms'] || record[:cache_held_ms]).to_i.positive? }
    end
  end
end
