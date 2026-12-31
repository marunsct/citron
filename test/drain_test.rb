require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/fake_gpu'
require_relative 'support/server_rig'

# Taking a GPU out of service and back over HTTP: who serves meanwhile, what
# becomes of its conversations, and everything that can come in between.
class DrainTest < Minitest::Test
  include FakeGpu

  def open(gpus: 2, **options)
    ServerRig.open(gpu_index: gpus == 1 ? nil : (1..gpus).to_a, **options) do |rig|
      rig.engines.each { |engine| engine.reply = rig.tokens('Hello.') if engine.is_a?(FakeEngine) }
      rig.wait_until { states(rig).none?('loading') } unless options.key?(:setup)
      yield rig, *rig.engines
    end
  end

  def states(rig) = rig.get('/props').json['replicas'].map { |r| r['state'] }
  def health(rig) = rig.get('/health').then { |r| [r.code, r.json['status']] }
  def admin(rig, action, gpu = 2, query = '') = rig.post("/admin/gpus/#{gpu}/#{action}#{query}", '')
  def refusal(response) = [response.code, response.error['code']]
  def gpu_of(response) = response.json.dig('timings', 'gpu')

  def drain(rig, gpu = 2)
    reply = admin(rig, 'drain', gpu)
    assert_equal 202, reply.code, reply.body
    rig.wait_until { rig.get('/admin/gpus').json.find { |g| g['gpu'] == gpu }['state'] == 'drained' }
  end

  def test_a_drained_gpu_serves_nobody_until_it_is_resumed
    plan = [1, 2].map { |gpu| {gpu: gpu, total: 100+gpu} }
    device = {index: 2, heap: 1000, budget: 900, usage: 300, pci: nil}
    Citron::Compute.stub(:devices, [device]) do
      open(plan: plan, parallel: 2) do |rig, _, second|
        drain(rig)
        assert_equal [{'gpu' => 1, 'state' => 'ready', 'busy' => 0, 'slots' => 2, 'n_ctx' => 4096, 'vram' => {'planned' => 101}},
                      {'gpu' => 2, 'state' => 'drained', 'busy' => 0, 'slots' => 2, 'n_ctx' => 4096, 'vram' => {'planned' => 102, 'used' => 400}}],
                     rig.get('/admin/gpus').json
        assert_equal 1, second.unloads
        assert_equal [[200, 'degraded'], %w[ready drained]], [health(rig), states(rig)]
        assert_equal [1]*6, Array.new(6) { |i| Thread.new { rig.chat("Hi #{i}") } }.map { |t| gpu_of(t.value) }
        assert_includes rig.get('/metrics').body, %(citron_replica_state{gpu="2",state="drained"} 1\n)
        # Nor does the thread that brings failed GPUs back.
        assert_empty rig.app.send(:retries)
        assert_equal 202, admin(rig, 'drain').code
        assert_equal 202, admin(rig, 'resume').code
        rig.wait_until { states(rig) == %w[ready ready] }
        assert_equal [200, 'ok'], health(rig)
        rig.engines[0].hold
        busy = Thread.new { rig.chat }
        rig.wait_until { rig.app.live_requests.size == 1 }
        assert_equal 2, gpu_of(rig.chat)
        rig.engines[0].release
        busy.join
        assert_equal 1, second.unloads
      end
    end
  end

  def test_a_request_that_runs_there_ends_first
    open(parallel: 2) do |rig, first, second|
      [first, second].each(&:hold)
      clients = Array.new(2) { |i| Thread.new { rig.chat("Hi #{i}") }.tap { rig.wait_until { rig.engines.sum { |e| e.requests.size } == i+1 } } }
      assert_equal 1, second.requests.size
      reply = admin(rig, 'drain')
      assert_equal [202, 'draining', 1], [reply.code, *reply.json.values_at('state', 'busy')]
      assert_equal [200, 'degraded'], health(rig)
      first.release
      assert_equal [1]*4, Array.new(4) { gpu_of(rig.chat) }
      assert_equal [%w[ready draining], 0], [states(rig), second.unloads]
      second.release
      assert_equal [1, 2], clients.map { |c| gpu_of(c.value) }
      rig.wait_until { states(rig) == %w[ready drained] }
      assert_equal 1, second.unloads
    end
  end

  # Resumed before it was empty: nothing was unloaded, so nothing loads.
  def test_a_drain_can_be_called_off
    open(parallel: 2) do |rig, first, second|
      loads = 0
      second.define_singleton_method(:load) { loads += 1; super() }
      [first, second].each(&:hold)
      clients = Array.new(2) { |i| Thread.new { rig.chat("Hi #{i}") }.tap { rig.wait_until { rig.engines.sum { |e| e.requests.size } == i+1 } } }
      3.times do
        assert_equal 202, admin(rig, 'drain').code
        assert_equal 202, admin(rig, 'resume').code
        rig.wait_until { states(rig) == %w[ready ready] }
      end
      # Nobody waits any more for the request there to end.
      rig.wait_until { rig.app.send(:admin_tasks).none?(&:alive?) }
      [first, second].each(&:release)
      assert_equal [200, 200], clients.map { |c| c.value.code }
      assert_equal [%w[ready ready], 0], [states(rig), second.unloads]
      assert_operator loads, :<=, 3
      drain(rig)
      assert_equal 1, second.unloads
    end
  end

  def test_the_last_gpu_goes_only_by_force
    open(gpu_retry: 0) do |rig, *|
      drain(rig, 2)
      assert_equal [409, 'last_gpu'], refusal(admin(rig, 'drain', 1))
      assert_equal 200, rig.chat.code
      assert_equal 202, admin(rig, 'drain', 1, '?force=1').code
      rig.wait_until { states(rig) == %w[drained drained] }
      assert_equal [503, 'drained'], health(rig)
      refused = rig.chat
      assert_equal [503, 'unavailable', nil], [*refusal(refused), refused['retry-after']]
      assert_equal 202, admin(rig, 'resume', 2).code
      assert_equal 2, gpu_of(rig.chat)
      assert_equal %w[drained ready], states(rig)
    end
    # The one GPU of a server that names none.
    open(gpus: 1) do |rig, engine|
      assert_equal [409, 'last_gpu'], refusal(admin(rig, 'drain', 'default'))
      engine.hold
      client = Thread.new { rig.chat }
      rig.wait_until { engine.requests.size == 1 }
      waiting = Thread.new { rig.chat }
      rig.wait_until { rig.get('/props').json['queue']['queued'] == 1 }
      assert_equal 202, admin(rig, 'drain', 'default', '?force=1').code
      assert_equal [503, 'unavailable'], refusal(waiting.value)
      engine.release
      assert_equal 200, client.value.code
      rig.wait_until { states(rig) == %w[drained] }
      admin(rig, 'resume', 'default')
      assert_equal 200, rig.chat.code
    end
  end

  # A GPU that has yet to load is not loaded for nothing, and one that
  # loads right now is emptied again.
  def test_draining_a_gpu_that_loads
    gate, loading = Queue.new, Queue.new
    setup = lambda do |engine|
      engine.define_singleton_method(:loads) { @loads.to_i }
      engine.define_singleton_method(:load) { @loads = loads+1; loading << gpu; gate.pop if gpu == 2 && @loads == 1; super() }
    end
    ServerRig.open(gpu_index: [1, 2, 3], setup: setup) do |rig|
      _, second, third = rig.engines
      rig.wait_until { states(rig) == %w[ready loading loading] }
      rig.wait_until { loading.size == 2 }
      assert_equal 202, admin(rig, 'drain', 3).code
      rig.wait_until { states(rig) == %w[ready loading drained] }
      assert_equal 202, admin(rig, 'drain', 2).code
      sleep 0.05
      assert_equal 'draining', states(rig)[1]
      gate << 1
      rig.wait_until { states(rig) == %w[ready drained drained] }
      assert_equal [1, 0, 1, 1], [second.loads, third.loads, second.unloads, third.unloads]
      [2, 3].each { |gpu| admin(rig, 'resume', gpu) }
      rig.wait_until { states(rig) == %w[ready]*3 }
      assert_equal [2, 1], [second.loads, third.loads]
    end
  end

  # Another program took the memory meanwhile: a failed GPU like any other.
  def test_a_gpu_that_cannot_be_resumed_is_tried_again
    allowed = false
    open(gpu_retry: 0.05, retry_check: ->(_) { allowed }) do |rig, _, second|
      drain(rig)
      second.fail_load = Citron::GpuError.new('GPU memory is full')
      assert_equal 202, admin(rig, 'resume').code
      rig.wait_until { states(rig) == %w[ready failed] }
      assert_equal 'GPU memory is full', rig.get('/admin/gpus').json[1]['error']
      assert_equal 200, rig.chat.code
      second.fail_load = nil
      allowed = true
      rig.wait_until { states(rig) == %w[ready ready] }
    end
  end

  # Somebody wants the card for something else: no more attempts to load it.
  def test_a_failed_gpu_can_be_drained
    loads = 0
    setup = lambda do |engine|
      next unless engine.gpu == 2
      engine.fail_load = Citron::GpuError.new('Vulkan returned -4')
      engine.define_singleton_method(:load) { loads += 1; super() }
    end
    open(gpu_retry: 0.02, retry_check: ->(_) { true }, setup: setup) do |rig, _, second|
      rig.wait_until { loads >= 2 }
      drain(rig)
      seen = loads
      sleep 0.1
      assert_operator loads, :<=, seen+1
      assert_equal %w[ready drained], states(rig)
      second.fail_load = nil
      # Resuming a failed one tries at once.
      admin(rig, 'resume')
      rig.wait_until { states(rig) == %w[ready ready] }
    end
    open(gpu_retry: 0) do |rig, *|
      step = Object.new
      def step.call = raise('released twice')
      assert_raises(Citron::EngineError) { rig.app.replicas[1].slot_scheduler.run(:shared, ->(pause, _) { pause.call(step) }) }
      %w[drain resume].each { |action| assert_equal [409, 'gpu_stopped'], refusal(admin(rig, action)) }
    end
  end

  def test_who_may_use_admin
    open do |rig, *|
      as = ->(method, path, headers) { rig.public_send(method, path, *('{}' if method == :post), headers) }
      # Another name for this machine: a page whose name was made to point here.
      proxied = %w[X-Forwarded-For X-Forwarded-Host X-Real-IP Forwarded Via].map { |name| {name => '10.0.0.1'} } << {'X-Forwarded-Proto' => 'https'}
      [{'Host' => 'evil.example'}, *proxied].each do |headers|
        assert_equal [403, 'unauthorized'], refusal(as.(:get, '/admin/gpus', headers))
        assert_equal [403, 'unauthorized'], refusal(as.(:post, '/admin/gpus/2/drain', headers))
      end
      assert_equal [415, 'invalid_request'], refusal(as.(:post, '/admin/gpus/2/drain', {'Content-Type' => 'text/plain'}))
      assert_equal 405, rig.get('/admin/gpus/2/drain').code
      assert_equal 405, rig.post('/admin/gpus', '').code
      assert_equal [404, 'not_found'], refusal(admin(rig, 'drain', 7))
      assert_equal [404, 404], [rig.get('/admin/other').code, admin(rig, 'explode').code]
      assert_includes rig.get('/props').json['citron']['features'], 'admin_gpus'
      assert_equal %w[ready ready], states(rig)
    end
    # A proxy that adds no header looks like this machine.
    open(allow_host: ['citron.example']) do |rig, *|
      assert_equal [403, 'unauthorized'], refusal(rig.get('/admin/gpus'))
      assert_equal [403, 'unauthorized'], refusal(admin(rig, 'drain'))
      assert_match(/--admin-token/, rig.get('/admin/gpus').error['message'])
    end
    open(admin_token: 's3cret', allow_host: ['citron.example']) do |rig, *|
      assert_equal 200, rig.get('/admin/gpus', 'Authorization' => 'Bearer s3cret').code
    end
    open(admin_token: 's3cret') do |rig, *|
      assert_equal [401, 'unauthorized'], refusal(rig.get('/admin/gpus'))
      ['Bearer wrong', 'Basic s3cret', 's3cret', 'Bearer s3cret2'].each { |given| assert_equal 401, rig.get('/admin/gpus', 'Authorization' => given).code }
      assert_equal 'Bearer', rig.get('/admin/gpus')['www-authenticate']
      # The token is enough, wherever the request comes from.
      headers = {'Authorization' => 'Bearer s3cret', 'Host' => 'server.example', 'X-Forwarded-For' => '10.0.0.1'}
      assert_equal 200, rig.get('/admin/gpus', headers).code
      assert_equal 202, rig.post('/admin/gpus/2/drain', '', headers).code
    end
  end

  # --- with the real prompt cache

  # cache: options of PromptCache.
  def serve(cache: {}, store: fake_store, **options)
    engine = lambda do |_index, _gpu, capacity, slots|
      Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: 16, store: store, **cache)
    end
    opened = ->(*, slots:, lifetime:, **, &ready) { lifetime.defer { @freed = @freed.to_i+1 }; ready.call(Target.new(slots)) }
    Citron::Qwen4Verifier.stub(:open, opened) do
      open(engine: engine, **{context_size: 80_000, parallel: 2}.merge(options)) do |rig, *caches|
        rig.app.instance_variable_get(:@store).close
        rig.app.instance_variable_set(:@store, store)
        caches.each { |c| c.instance_variable_set(:@vocab, rig.app.instance_variable_get(:@vocab)) }
        yield rig, caches, store
      end
    end
  end

  def words(tag, n) = Array.new(n) { |i| "#{tag}#{i}" }.join(' ')

  # Read a prompt and stop there.
  def read(rig, text, key, **body)
    reply = rig.chat(text, prompt_cache_key: key, n_predict: 0, **body)
    assert_equal 200, reply.code, reply.body
    reply.json['timings']
  end

  def test_the_other_gpu_goes_on_with_its_conversations
    serve do |rig, caches, store|
      # Two on each, the last ones on the second GPU.
      keys = %w[a b c d]
      keys.each { |key| read(rig, words(key, 1500), key) }
      moved = keys.map { |key| rig.app.request_log.records.find { |r| r['key'] == rig.app.send(:key_name, key) }['gpu'] }
      # With nothing running, all went to the first; the second gets its share here.
      assert_equal ['GPU 1']*4, moved
      drain(rig, 1)
      assert_equal [nil, 1], [caches[0].instance_variable_get(:@target), @freed]
      assert_empty caches[0].residents
      timings = keys.to_h { |key| [key, read(rig, "#{words(key, 1500)} and more", key)] }
      timings.each do |key, t|
        assert_equal [2, 'parked'], t.values_at('gpu', 'cache_path'), key
        assert_operator t['cache_n'], :>=, 2048
      end
      admin(rig, 'resume', 1)
      rig.wait_until { states(rig) == %w[ready ready] }
      # And back again, by way of the second GPU's drain.
      drain(rig, 2)
      t = read(rig, "#{words('d', 1500)} and more yet", 'd')
      assert_equal [1, 'parked'], t.values_at('gpu', 'cache_path')
      assert_operator t['cache_n'], :>=, 2048
      assert_equal 0, store.stats.to_h[:evictions].values.sum - store.stats.to_h[:evictions]['replaced'].to_i
    end
  end

  # An idle conversation there need not wait for the request beside it.
  def test_a_conversation_is_fetched_from_a_gpu_that_still_drains
    serve do |rig, caches, _|
      read(rig, words('idle', 1500), 'idle')
      hold = Queue.new
      started = Queue.new
      target = caches[0].instance_variable_get(:@target)
      target.define_singleton_method(:step) { |id| started << 1; hold.pop; @script = [151_645]; super(id) }
      busy = Thread.new { rig.chat(words('busy', 50), prompt_cache_key: 'busy') }
      started.pop
      assert_equal 202, admin(rig, 'drain', 1).code
      fetched = Thread.new { read(rig, "#{words('idle', 1500)} more", 'idle') }
      sleep 0.05
      # A step of the fake GPU holds the thread; a real one takes milliseconds.
      hold << 1
      t = fetched.value
      assert_equal [2, 'parked'], t.values_at('gpu', 'cache_path')
      assert_equal 200, busy.value.code
      rig.wait_until { states(rig) == %w[drained ready] }
    end
  end

  # What finds no room in RAM goes to disk if there is a way, and is not
  # missed silently if there is none.
  def test_a_full_store_overflows_to_disk
    Dir.mktmpdir do |dir|
      store = fake_store
      room = store.budget
      store.define_singleton_method(:budget) { room }
      store.disk = Citron::DiskTier.new(dir, max_mib: 100, ttl_hours: 1, fingerprint: 'x')
      store.overflow = 1024**3
      serve(store: store, parallel: 6, context_size: 240_000) do |rig, *|
        keys = %w[a b c d e f]
        keys.each { |key| read(rig, words(key, 1500), key) }
        # Three of them, by their tokens and rows.
        room = 3.5*16*rig.app.request_log.records.last['prompt_tokens']
        drain(rig, 1)
        rig.wait_until { store.overflow_pending.zero? }
        room *= 10
        paths = keys.reverse.map { |key| read(rig, "#{words(key, 1500)} more", key)['cache_path'] }
        assert_equal 'parked', paths.first
        assert_includes paths, 'disk'
        refute_includes paths, 'none'
      end
    end
  end

  def test_the_server_stops_while_a_gpu_drains
    Dir.mktmpdir do |dir|
      store = fake_store
      store.disk = Citron::DiskTier.new(dir, max_mib: 100, ttl_hours: 1, fingerprint: 'x')
      serve(store: store, shutdown_grace: 0.1) do |rig, caches, _|
        read(rig, words('idle', 1500), 'idle')
        started = Queue.new
        caches[0].instance_variable_get(:@target).define_singleton_method(:step) { |id| started << 1; sleep 0.005; @script = [100]; super(id) }
        busy = Thread.new { rig.chat(words('busy', 50), prompt_cache_key: 'busy') }
        started.pop
        assert_equal 202, admin(rig, 'drain', 1).code
        rig.stop
        rig.wait_until { rig.app.closing? }
        assert rig.stopped?, 'the server did not stop'
        assert_equal 503, busy.value.code
        # What it held idle was saved all the same.
        assert_operator store.disk.size, :>=, 1
        refute_match(/could not/, rig.log)
      end
    end
  end

  def test_unloading_keeps_the_latest_conversations
    fake_caches(slots: 3, sessions: 3) do |(cache), _, store|
      a, b, c = Array.new(3) { text(3000) }
      [[a, 'A'], [b, 'B'], [c, 'C'], [a, 'A']].each { |ids, key| warm(cache, ids, key) }
      store.release(['C'])
      assert_equal [2, 0], cache.unload
      assert_equal %w[B A], store.entries.map(&:key)
      assert_empty cache.residents
      assert_equal [0, 0], cache.unload
      # The next request opens the graphs again.
      assert_equal 'parked', warm(cache, a+[1], 'A').path
    end
    # No room at all: the next miss says why.
    fake_caches(store: fake_store(ram_mib: 0)) do |(cache), _, _|
      ids = text(3000)
      warm(cache, ids, 'A')
      assert_equal [0, 1], cache.unload
      assert_equal 'evicted', warm(cache, ids+[1], 'A').cause
    end
  end

  # A parked conversation takes its checkpoints along: they count once.
  def test_unloading_drops_nothing_that_fits
    fake_caches(slots: 4, state: 20_000) do |(cache), _, store|
      4.times { |i| warm(cache, text(5000), "K#{i}") }
      room = cache.checkpoint_bytes + 4*(16*5000 + 20_000)
      store.define_singleton_method(:budget) { room }
      assert_equal [4, 0], cache.unload
      assert_equal 4, store.entries.size
    end
  end

  def test_memory_is_freed_when_parking_fails
    fake_caches do |(cache), (target), store|
      warm(cache, text(3000), 'A')
      target.define_singleton_method(:transfer_kv) { |*| raise Citron::GpuError, 'Vulkan returned -4' }
      assert_raises(Citron::GpuError) { cache.unload }
      assert_nil cache.instance_variable_get(:@target)
      assert_empty store.entries
    end
  end
end
