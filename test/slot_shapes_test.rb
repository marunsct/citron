require 'minitest/autorun'
require_relative 'support/fake_gpu'
require_relative 'support/server_rig'

# GPUs with slots of different sizes behind one endpoint.
class SlotShapesTest < Minitest::Test
  include FakeGpu
  # Two slots of 4000 tokens, and four of 1000.
  SHAPES = {gpu_index: [1, 2], parallel: [2, 4], context_size: [8000, 4000]}.freeze

  def open(**options)
    ServerRig.open(**SHAPES, **options) do |rig|
      rig.engines.each { |engine| engine.reply = rig.tokens('Hello.') if engine.is_a?(FakeEngine) }
      rig.wait_until { states(rig).none?('loading') }
      yield rig, *rig.engines
    end
  end

  def states(rig) = rig.get('/props').json['replicas'].map { |r| r['state'] }
  def words(n) = 'word '*n
  def gpu_of(response) = response.json.dig('timings', 'gpu')
  def ask(rig, n, **body) = Thread.new { rig.chat(words(n), **body) }

  def test_the_server_says_what_each_gpu_holds
    open do |rig, first, second|
      assert_equal [[4000, 2], [1000, 4]], [first, second].map { |e| [e.capacity, e.slots] }
      props = rig.get('/props').json
      assert_equal [6, 4000], [props['total_slots'], props.dig('default_generation_settings', 'n_ctx')]
      assert_equal [[1, 2, 4000], [2, 4, 1000]], props['replicas'].map { |r| r.values_at('gpu', 'slots', 'n_ctx') }
      assert_equal [4000]*2 + [1000]*4, rig.get('/slots').json.map { |slot| slot['n_ctx'] }
      assert_equal 1000, rig.get('/admin/gpus').json[1]['n_ctx']
    end
  end

  def test_a_prompt_only_goes_where_it_fits
    open do |rig, first, second|
      assert_equal [2]*3, Array.new(3) { gpu_of(rig.chat(words(20), max_tokens: 50)) }
      assert_equal [1]*3, Array.new(3) { gpu_of(rig.chat(words(1500), max_tokens: 50)) }
      # Room for the reply counts as well.
      assert_equal 1, gpu_of(rig.chat(words(20), max_tokens: 2000))
      # A client that does not say gets the larger slot too: a reply may be long.
      assert_equal 1, gpu_of(rig.chat(words(20)))
      too_long = rig.chat(words(4100))
      assert_equal [400, 'context_length_exceeded', 4000], [too_long.code, *too_long.error.values_at('code', 'context_size')]
      assert_equal [5, 3], [first, second].map { |engine| engine.requests.size }
    end
  end

  # The reply's limit is that of the slot it got.
  def test_limits_follow_the_gpu
    open(reasoning: 'high', thinking_guard: true, answer_reserve: 100) do |rig, first, second|
      rig.engines.each { |engine| engine.reply = rig.tokens('Thinking.</think>Hello.') }
      rig.chat(words(20))
      large = first.requests.last
      assert_equal 4000, large.ids.size+large.limit
      assert_equal 202, rig.post('/admin/gpus/1/drain', '').code
      rig.wait_until { states(rig) == %w[drained ready] }
      assert_equal 200, rig.chat(words(20)).code
      small = second.requests.last
      assert_equal 1000, small.ids.size+small.limit
      budgets = [large, small].map { |request| request.sampling.instance_variable_get(:@budget) }
      assert_equal [large.limit-100, small.limit-100], budgets
      rig.chat(words(20), max_tokens: 50)
      assert_equal 50, second.requests.last.limit
    end
  end

  # One long request waits for the large slots; those behind it do not.
  def test_a_long_request_does_not_hold_up_the_line
    open do |rig, first, second|
      first.hold
      busy = Array.new(2) { |i| ask(rig, 1500+i, max_tokens: 9) }
      rig.wait_until { first.requests.size == 2 }
      long = ask(rig, 1600, max_tokens: 9)
      rig.wait_until { rig.get('/props').json['queue']['queued'] == 1 }
      assert_equal [2]*5, Array.new(5) { gpu_of(rig.chat('Hi', max_tokens: 9)) }
      assert long.alive?
      first.release
      assert_equal [1, 1, 1], [*busy, long].map { |t| gpu_of(t.value) }
    end
  end

  # Nobody waits for slots that nobody will bring back.
  def test_the_large_slots_go_out_of_service
    open(gpu_retry: 0) do |rig, first, second|
      first.hold
      busy = Array.new(2) { ask(rig, 1500, max_tokens: 9) }
      rig.wait_until { first.requests.size == 2 }
      long = ask(rig, 1600, max_tokens: 9)
      streamed = ask(rig, 1600, max_tokens: 9, stream: true)
      # Its prompt fits the small ones, not all it asked for.
      wide = ask(rig, 500, max_tokens: 2500)
      rig.wait_until { rig.get('/props').json['queue']['queued'] == 3 }
      assert_equal 202, rig.post('/admin/gpus/1/drain', '').code
      refused = long.value
      assert_equal [503, 'unavailable'], [refused.code, refused.error['code']]
      assert_match(/slots for a prompt of \d+ tokens/, refused.error['message'])
      assert_equal 'unavailable', streamed.value.events[-2].dig('error', 'code')
      assert_equal [2, 1000], [gpu_of(wide.value), second.requests.last.then { |r| r.ids.size+r.limit }]
      # A new one hears it at once, though every slot is taken.
      second.hold
      others = Array.new(4) { ask(rig, 5, max_tokens: 9) }
      rig.wait_until { second.requests.size == 5 }
      assert_equal 503, rig.chat(words(1500), max_tokens: 9).code
      second.release
      assert_equal [200]*4, others.map { |t| t.value.code }
      first.release
      assert_equal [200, 200], busy.map { |t| t.value.code }
      rig.wait_until { states(rig) == %w[drained ready] }
      assert_equal 202, rig.post('/admin/gpus/1/resume', '').code
      assert_equal 1, gpu_of(rig.chat(words(1500), max_tokens: 9))
    end
  end

  # A long request that lost the only GPU that holds it runs there again.
  def test_a_lost_request_runs_again_where_it_fits
    open do |rig, first, second|
      first.fail(Citron::GpuError.new('Vulkan returned -4'))
      assert_equal 1, gpu_of(rig.chat(words(1500), max_tokens: 9))
      second.fail(Citron::GpuError.new('Vulkan returned -4'))
      assert_equal 1, gpu_of(rig.chat('Hi', max_tokens: 9))
      # Recording its graphs would only fail again.
      first.fail_prepare = Citron::GpuError.new('GPU memory is full')
      assert_equal 500, rig.chat(words(1500), max_tokens: 9).code
      assert_equal 200, rig.chat('Hi', max_tokens: 9).code
    end
  end

  def test_a_conversation_moves_once_it_outgrows_its_slot
    store = fake_store
    engine = ->(_index, _gpu, capacity, slots) { Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: 16, store: store) }
    opened = ->(*, slots:, **, &ready) { ready.call(Target.new(slots)) }
    Citron::Qwen4Verifier.stub(:open, opened) do
      open(engine: engine, context_size: [40_000, 20_000]) do |rig, *caches|
        app = rig.app
        app.instance_variable_get(:@store).close
        app.instance_variable_set(:@store, store)
        caches.each { |cache| cache.instance_variable_set(:@vocab, app.instance_variable_get(:@vocab)) }
        read = ->(n) { rig.chat(words(n), prompt_cache_key: 'K', max_tokens: 1).tap { |r| assert_equal 200, r.code, r.body }.json['timings'] }
        caches.each { |cache| cache.instance_variable_get(:@target).script = Array.new(20, 100) }
        assert_equal 2, read.(4000)['gpu']
        grown = read.(6000)
        assert_equal [1, 'parked'], grown.values_at('gpu', 'cache_path')
        assert_operator grown['cache_n'], :>=, 2048
        # Shortened by its client, it goes on in a small slot if the large ones are taken.
        assert_equal 1, read.(3000)['gpu']
        rig.post('/admin/gpus/1/drain', '')
        back = read.(3000)
        assert_equal [2, 'parked'], back.values_at('gpu', 'cache_path')
        assert_operator back['cache_n'], :>=, 2048
      end
    end
  end
end
