require 'minitest/autorun'
require_relative 'support/fake_gpu'
require_relative 'support/server_rig'

# The whole server with the real prompt cache on two GPUs that fail at any
# call, while clients continue, rewrite, share, pin and release conversations,
# stream, and hang up. The stand-in GPU's reply depends on every token it
# believes to hold, so a request gives the same reply wherever, and however
# often, it runs. CITRON_STRESS_SEEDS=1-100 runs more, FAIL=0.01 fails more.
class FailingCacheTest < Minitest::Test
  include FakeGpu
  FIRST, LAST = (ENV['CITRON_STRESS_SEEDS'] || '1-2').split('-').map(&:to_i)

  class Target < FakeGpu::Target
    class << self
      # fail: called before each call to the GPU; true fails it.
      attr_accessor :fail, :words, :ending
    end

    %i[prefill transfer_kv append_kv swap_slot snapshot rewind].each do |name|
      define_method(name) do |*args, **options, &block|
        raise Citron::GpuError, 'Vulkan returned -4' if Target.fail.call
        super(*args, **options, &block)
      end
    end

    def step(id)
      raise Citron::GpuError, 'Vulkan returned -4' if Target.fail.call
      self.script = [0]
      super
      sum = tokens.last(40).each_with_index.sum { |t, i| t*(i+7) } + tokens.size*31
      [(sum % 23).zero? ? Target.ending : Target.words[sum % Target.words.size], 1.0].pack('L<e')
    end
  end

  def test_every_request_gets_the_reply_it_would_without_failures
    (FIRST..(LAST || FIRST)).each { |seed| run_clients(seed) }
  end

  # GPUs with slots of their own, which somebody also takes out of service and
  # brings back all the time. Short slots leave no room for some of the
  # prompts, which must neither get stuck nor end up there.
  def test_every_request_gets_its_reply_while_gpus_come_and_go
    (FIRST..(LAST || FIRST)).each { |seed| run_clients(seed+1000, context_size: [60_000, 40_000], parallel: [3, 5]) { |rig, rng| come_and_go(rig, rng) } }
  end

  def come_and_go(rig, rng)
    until @finished
      gpu = rng.rand(1..2)
      reply = rig.post("/admin/gpus/#{gpu}/#{%w[drain resume].sample(random: rng)}", '')
      assert_includes [202, 409], reply.code, reply.body
      @lock.synchronize { @results[reply.json['state'] || 'last'] += 1 }
      sleep rng.rand*0.03
    end
    [1, 2].each { |gpu| assert_equal 202, rig.post("/admin/gpus/#{gpu}/resume", '').code }
  end

  def run_clients(seed, context_size: 60_000, parallel: 3)
    rng, @lock = Random.new(seed), Mutex.new
    failing = 0
    Target.fail = -> { failing.positive? && @lock.synchronize { rng.rand } < failing }
    # Little room, so that conversations are evicted too.
    store = fake_store(ram_mib: 1)
    engine = lambda do |_index, gpu, capacity, slots|
      Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: 12, store: store, pins: 3, sync: true, gpu_index: gpu, stable: (512 if seed.odd?))
    end
    open = ->(*, slots:, **, &ready) { ready.call(Target.new(slots)) }
    @replies, @results = {}, Hash.new(0)
    Citron::Qwen4Verifier.stub(:open, open) do
      ServerRig.open(engine: engine, gpu_index: [1, 2], context_size: context_size, parallel: parallel, queue_depth: 40, gpu_retry: 0.05) do |rig|
        app = rig.app
        app.instance_variable_get(:@store).close
        app.instance_variable_set(:@store, store)
        rig.engines.each { |cache| cache.instance_variable_set(:@vocab, app.instance_variable_get(:@vocab)) }
        Target.words, Target.ending = rig.tokens('alpha beta gamma delta one two three four five six seven'), 151_645
        rig.wait_until { rig.get('/health').json['status'] == 'ok' }
        failing = (ENV['FAIL'] || 0.004).to_f
        @finished = false
        other = Thread.new { yield rig, Random.new(seed) } if block_given?
        Array.new(8) { |c| Thread.new { client(rig, c, Random.new(seed*100+c)) } }.each(&:join)
        failing = 0
        @finished = true
        other&.join
        rig.wait_until(20) { rig.get('/health').json['status'] == 'ok' && app.live_requests.empty? }
        assert_operator @results[:ok], :>, (other ? 20 : 40), "seed #{seed}: #{@results}"
        if other
          assert_operator @results.values_at('draining', 'drained').sum, :>, 0, "seed #{seed}: #{@results}"
          # Prompts too long for the second GPU never got there.
          assert rig.app.request_log.records(type: 'request').all? { |r| r['gpu'] != 'GPU 2' || r['prompt_tokens'] < 8000 }
        end
        STDERR.puts "seed #{seed}: #{@results}" if ENV['SHOW']
        nothing_left(rig, store, "seed #{seed}")
      end
    end
  end

  def client(rig, number, rng)
    rules = Array.new(900) { |i| "rule#{i}" }.join(' ')
    4.times do |n|
      # Some agents share a key.
      key = rng.rand < 0.4 ? "shared#{rng.rand(2)}" : "own#{number}-#{n}"
      talk = [{role: 'system', content: rules}, {role: 'user', content: "task #{number} #{n} #{Array.new(rng.rand(50..1500)) { |i| "w#{i*number}" }.join(' ')}"}]
      rig.chat(messages: talk.first(1)+[{role: 'user', content: 'x'}], prompt_cache_key: key, n_predict: 0, citron: {cache_pin: true}) if rng.rand < 0.2
      rng.rand(1..5).times do
        body = {messages: talk, prompt_cache_key: key, max_tokens: 60, temperature: 0, stream: rng.rand < 0.3}
        if rng.rand < 0.06
          gone = rig.socket('/v1/chat/completions', body)
          sleep rng.rand*0.05
          gone.close
        end
        response = rig.post('/v1/chat/completions', body)
        reply = reply(response, body[:stream]) or next
        # With the larger slots out of service, a smaller one ends it early.
        record = rig.app.request_log.records(type: 'request').find { |r| r['id'] == response['x-request-id'] }
        next if record['finish_reason'] == 'length' && record['generated_tokens'] < 60
        first = @lock.synchronize { @replies[talk.inspect] ||= reply }
        assert_equal first, reply
        talk += [{role: 'assistant', content: reply}, {role: 'user', content: "next #{rng.rand(1000)}"}] unless rng.rand < 0.25
        talk[1] = talk[1].merge(content: "#{talk[1][:content]} edited") if rng.rand < 0.05
      end
      rig.post('/v1/cache/release', {prompt_cache_key: key}) if rng.rand < 0.4
    end
  end

  # The reply's text; nil if the request failed twice, or while it streamed.
  def reply(response, stream)
    events = response.events.grep(Hash) if stream && response.code == 200
    result = if response.code != 200 then response.error['code'] || :failed
             else events&.any? { |event| event['error'] } ? :cut : :ok
             end
    @lock.synchronize { @results[result] += 1 }
    assert_includes [:ok, :cut, :failed, 'gpu_reset', 'unavailable'], result
    return unless result == :ok
    stream ? events.filter_map { |e| e.dig('choices', 0, 'delta', 'content') }.join : response.json.dig('choices', 0, 'message', 'content').to_s
  end

  def nothing_left(rig, store, seed)
    scheduler, router = %i[@scheduler @router].map { |name| rig.app.instance_variable_get(name) }
    rig.wait_until { scheduler.active.zero? }
    assert_equal scheduler.groups, scheduler.instance_variable_get(:@free), seed
    assert_empty router.instance_variable_get(:@claims), seed
    assert_empty store.stats.instance_variable_get(:@in_flight), seed
    rig.engines.each { |cache| assert_equal [0, []], [cache.busy_slots, cache.running], seed }
    records = rig.app.request_log.records(type: 'request')
    ids = records.map { |record| record['id'] }
    assert_equal ids.uniq, ids, seed
    # Each knows where its time went, moves and lost runs included.
    records.select { |record| record.key?('tail_ms') }.each do |record|
      terms = record.values_at(*%w[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms])
      assert_operator terms.min, :>=, 0, "#{seed}: #{record}"
      assert_in_delta record['duration_ms'], terms.sum, 5, "#{seed}: #{record}"
    end
    # What the stand-in raises when a restored state is another's.
    refute_match(/wrong|copy does not end|could not explain|undefined/, rig.log, seed)
  end
end
