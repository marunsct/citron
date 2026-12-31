require 'minitest/autorun'
require 'tmpdir'
require_relative 'support/server_rig'

# A server whose GPUs fail, over HTTP: what clients get, which GPUs serve,
# and that nothing (a slot, a place in line, a looped place) stays taken.
class ReliabilityTest < Minitest::Test
  Stale = Citron::PromptCache::Stale

  # Loses its device state as PromptCache does: a failure in one request resets
  # the graphs, and every other request here gets Stale at its next pause. It
  # has as many slots as the queue believes, and says which ones are busy.
  class Engine < FakeEngine
    Resident = Citron::PromptCache::Resident
    # Called with the request's seed for each token: an error to raise, or nil.
    attr_accessor :fault
    attr_reader :prepared, :loads, :resets

    def initialize(...)
      super
      @busy, @keys, @prepared, @loads, @resets = Array.new(slots, false), Array.new(slots), 0, 0, 0
      publish
    end

    def load = (@loads += 1; super)
    def prepare(*) = (@prepared += 1; super)

    def move_out(slot, key, size)
      return false if @busy[slot] || @keys[slot] != key
      @keys[slot] = nil
      publish
      super
    end

    def generate(ids, limit, seed:, pause:, key: nil, loops: 1, **options)
      life = @life ||= Object.new
      slot = (0...slots).find { |s| !@busy[s] && @keys[s] == key } || @busy.index(false) or raise 'no free slot'
      @busy[slot], @keys[slot] = true, key
      publish
      turn = lambda do |*step|
        pause.call(*step)
        raise Stale, 'GPU state was reset by another request' unless life.equal?(@life)
      end
      client = nil
      super(ids, limit, seed: seed, pause: turn, key: key, loops: loops, **options) do |id|
        (e = @fault&.call(seed)) and raise e
        begin
          yield id
        rescue StandardError => e
          client = e
          raise
        end
      end
    rescue Stale, Cancelled
      raise
    rescue StandardError => e
      raise if e.equal?(client)
      @resets += 1
      @life, @busy, @keys = nil, Array.new(slots, false), Array.new(slots)
      raise
    ensure
      @busy[slot] = false if slot && life.equal?(@life)
      publish
    end

    private

    def publish = @residents = (0...slots).map { |s| Resident.new(s, @keys[s], @keys[s] ? 100 : 0, [], @busy[s], 1).freeze }.freeze
  end

  def lost = Citron::GpuError.new('Vulkan returned -4')

  def open(gpus: 2, **options)
    reply = 'Hello.'
    ServerRig.open(engine: Engine.method(:new), gpu_index: gpus == 1 ? nil : (1..gpus).to_a, **options) do |rig|
      rig.engines.each { |engine| engine.reply = rig.tokens(reply) }
      rig.wait_until { states(rig).none?('loading') }
      yield rig, *rig.engines
      idle!(rig) unless rig.app.closing?
    end
  end

  def states(rig) = rig.get('/props').json['replicas'].map { |r| r['state'] }
  def metric(rig, line) = rig.get('/metrics').body[/^#{Regexp.escape(line)} (\S+)$/, 1]&.to_i
  def records(rig) = rig.app.request_log.records(type: 'request')
  def text(response) = response.json.dig('choices', 0, 'message', 'content')
  def streamed(response) = response.events.grep(Hash).filter_map { |e| e.dig('choices', 0, 'delta', 'content') }.join

  # Nothing runs or waits, and nothing is still held.
  def idle!(rig)
    app = rig.app
    scheduler, router = %i[@scheduler @router].map { |name| app.instance_variable_get(name) }
    rig.wait_until { scheduler.active.zero? && app.live_requests.empty? }
    assert_equal scheduler.groups, scheduler.instance_variable_get(:@free)
    # A stream whose client left before the listener began to answer keeps
    # its place until it times out (Scheduler's claim_timeout).
    assert_empty scheduler.instance_variable_get(:@waiting).select(&:claimed)
    assert_empty router.instance_variable_get(:@places).select(&:started)
    assert_empty router.instance_variable_get(:@claims)
    app.replicas.each do |r|
      # A failed GPU that is tried again has a job now and then.
      rig.wait_until { %i[@jobs @active @waiting].all? { |name| r.slot_scheduler.instance_variable_get(name).empty? } }
      assert_equal r.failed?, scheduler.instance_variable_get(:@disabled)[r.index]
    end
  end

  def test_a_gpu_that_fails_every_request_leaves_service_and_nobody_notices
    open(gpu_retry: 0) do |rig, bad, good|
      bad.fail_prepare = lost
      assert_equal [200]*12, Array.new(12) { rig.chat.code }
      # A tie goes to the GPU that did not fail; load it to try the other.
      good.hold
      waiting = Array.new(6) { |i| Thread.new { rig.chat("Hi #{i}") }.tap { sleep 0.05 } }
      rig.wait_until { states(rig) == %w[failed ready] }
      good.release
      assert_equal [200]*6, waiting.map { |t| t.value.code }
      assert_equal 3, bad.prepared
      health = rig.get('/health')
      assert_equal [200, 'degraded'], [health.code, health.json['status']]
      assert_equal [{'gpu' => 1, 'state' => 'failed', 'error' => 'Vulkan returned -4'}, {'gpu' => 2, 'state' => 'ready'}], health.json['gpus']
      assert_equal [1, 0, 3, 3], ['citron_replica_state{gpu="1",state="failed"}', 'citron_replica_state{gpu="1",state="ready"}',
                                  'citron_gpu_failures_total{gpu="1"}', 'citron_requests_requeued_total{cause="gpu_failure"}'].map { |m| metric(rig, m) }
      assert_equal [['ok', nil], ['ok', 'gpu_failure']], records(rig).map { |r| r.values_at('status', 'requeued') }.uniq.sort_by(&:inspect).reverse
      assert_match(/GPU 1: OUT OF SERVICE after 3 failures/, rig.log)
    end
  end

  # Eight clients at once, one GPU that fails at once and so is always the
  # least busy: it used to take every request.
  def test_a_failing_gpu_does_not_draw_the_traffic
    open(parallel: 4, gpu_retry: 0) do |rig, bad, good|
      bad.fault = ->(_) { lost }
      good.token_delay = 0.002
      codes = Array.new(8) { |c| Thread.new { Array.new(25) { |i| rig.chat("Hi #{c} #{i}").code } } }.flat_map(&:value)
      assert_equal({200 => 200}, codes.tally)
      assert_equal %w[failed ready], states(rig)
      assert_operator bad.requests.size, :<=, 12
    end
  end

  def test_a_gpu_comes_back_once_it_loads_again
    checks = []
    fits = false
    check = ->(replica) { checks << replica.gpu_index; fits }
    open(gpus: 1, gpu_retry: 0.05, retry_check: check) do |rig, engine|
      engine.fail_prepare = lost
      engine.fail_load = Citron::GpuError.new('GPU memory is full')
      3.times { |i| assert_equal 500, rig.chat("Hi #{i}").code }
      assert_equal %w[failed], states(rig)
      down = rig.get('/health')
      assert_equal [503, 'failed'], [down.code, down.json['status']]
      refused = rig.chat
      assert_equal [503, 'unavailable', '5'], [refused.code, refused.error['code'], refused['retry-after']]
      # The model does not fit yet: nothing is loaded.
      rig.wait_until { checks.size >= 2 }
      assert_equal 0, engine.loads
      fits = true
      rig.wait_until { engine.loads >= 2 }
      assert_equal %w[failed], states(rig)
      engine.fail_prepare = engine.fail_load = nil
      rig.wait_until { states(rig) == %w[ready] }
      assert_equal [200, {'status' => 'ok', 'gpus' => [{'state' => 'ready'}]}], rig.get('/health').then { |r| [r.code, r.json] }
      assert_equal 200, rig.chat.code
      assert_equal 1, rig.log.scan('failed to load').size
    end
  end

  # Another program holds most of the second GPU: its weights are only read
  # again once what the server planned to take is there.
  def test_a_failed_gpu_is_tried_once_the_memory_plan_fits
    gib = 1024**3
    devices = [1, 2].map { |i| {index: i, heap: 24*gib, budget: 24*gib, usage: 0} }
    plan = [1, 2].map { |gpu| {gpu: gpu, total: 20*gib, available: 24*gib} }
    listed = 0
    Citron::Compute.stub(:devices, -> { listed += 1; devices }) do
      setup = ->(engine) { engine.fail_load = lost if engine.gpu == 2 }
      config = {values: {'vram-check' => true, 'vram-reserve' => 1024}, given: {}}
      devices[1][:budget] = 20*gib
      open(setup: setup, gpu_retry: 0.01, plan: plan, config: config) do |rig, _, second|
        rig.wait_until { listed >= 3 }
        assert_equal 1, second.loads
        second.fail_load = nil
        # What this process holds itself is in its budget, and does not count.
        devices[1].update(budget: 21*gib, usage: 13*gib)
        rig.wait_until { states(rig) == %w[ready ready] }
      end
      # Nothing to go by: try.
      [{plan: plan, config: {values: {'vram-check' => false}, given: {}}}, {plan: []}, {}, {plan: plan.map { |p| {**p, gpu: 7} }}].each do |options|
        devices[1][:budget] = 0
        open(setup: setup, gpu_retry: 0.01, **options) { |rig, _, other| rig.wait_until { other.loads >= 2 } }
      end
    end
  end

  def test_a_gpu_that_could_not_load_at_startup_is_tried_again
    setup = ->(engine) { engine.fail_load = lost if engine.gpu == 1 }
    open(setup: setup, gpu_retry: 0.05) do |rig, first|
      assert_equal 'degraded', rig.get('/health').json['status']
      first.fail_load = nil
      rig.wait_until { states(rig) == %w[ready ready] }
      assert_equal 'ok', rig.get('/health').json['status']
    end
  end

  def test_the_server_closes_while_a_failed_gpu_loads
    started = Queue.new
    open(gpus: 1, gpu_retry: 0.01) do |rig, engine|
      engine.fail_prepare = lost
      engine.define_singleton_method(:load) { started << 1; sleep 0.2; raise 'still lost' }
      3.times { |i| rig.chat("Hi #{i}") }
      started.pop
      rig.stop
      assert rig.stopped?, 'the server did not stop'
    end
  end

  # One dispatch fails: the request it was for and the others on that GPU all
  # run again, and the GPU stays.
  def test_one_failure_is_not_seen_by_any_client
    [{stream: false}, {stream: true}].each do |mode|
      open(gpus: 1, parallel: 3) do |rig, engine|
        engine.hold
        failing = true
        engine.fault = ->(seed) { lost if seed == 2 && failing.tap { failing = false } }
        clients = Array.new(3) { |i| Thread.new { rig.chat("Hi #{i}", seed: i, **mode) } }
        rig.wait_until { engine.requests.size == 3 }
        engine.release
        replies = clients.map(&:value)
        assert_equal ['Hello.']*3, replies.map { |r| mode[:stream] ? streamed(r) : text(r) }
        assert_equal %w[ready], states(rig)
        assert_equal 1, metric(rig, 'citron_gpu_failures_total{gpu="default"}')
        assert_equal 1, metric(rig, 'citron_requests_requeued_total{cause="gpu_failure"}')
        assert_operator metric(rig, 'citron_requests_requeued_total{cause="gpu_reset"}'), :<=, 2
        assert_equal ['ok']*3, records(rig).map { |r| r['status'] }
      end
    end
  end

  # A whole reply starts afresh, however much of it was generated.
  def test_a_reply_that_was_not_sent_yet_starts_over
    open do |rig, *engines|
      engines.each { |engine| engine.reply = rig.tokens('one two three four') }
      engines[0].fail(lost, after: 3)
      reply = rig.chat
      assert_equal ['one two three four', 2], [text(reply), reply.json.dig('timings', 'gpu')]
      assert_equal reply.json.dig('usage', 'completion_tokens'), engines[1].requests.last.reply.size
      assert_operator reply.json.dig('timings', 'queue_ms'), :>, 0
    end
  end

  # Reading the prompt again is no news to a client that shows progress.
  def test_the_progress_of_a_request_that_runs_again_never_goes_back
    open do |rig, *engines|
      engines.each { |engine| engine.prefill_chunk = 256 }
      engines[0].fail(lost)
      engines[1].cached = 300
      reply = rig.chat('word '*1500, stream: true, return_progress: true)
      progress = reply.events.grep(Hash).filter_map { |e| e['prompt_progress'] }
      processed = progress.map { |fields| fields['processed'] }
      assert_equal processed.sort, processed
      assert_equal progress.last['total'], processed.last
      assert_equal [['Hello.', 1], [1, 1]], [[streamed(reply), metric(rig, 'citron_requests_requeued_total{cause="gpu_failure"}')], engines.map { |e| e.requests.size }]
    end
  end

  # What a client has read cannot be taken back, so the request ends there.
  def test_a_stream_that_has_begun_never_runs_again
    open(gpus: 1) do |rig, engine|
      engine.reply = rig.tokens('one two three four')
      engine.fail(lost, after: 2)
      engine.fail(Stale.new('GPU state was reset by another request'), on: 2, after: 2)
      failed, reset = Array.new(2) { rig.chat(stream: true) }
      assert_equal ['one two']*2, [failed, reset].map { |r| streamed(r) }
      assert_equal [{'type' => 'server_error', 'message' => 'Inference failed'}, '[DONE]'], failed.events.last(2).then { |e, done| [e['error'], done] }
      assert_equal 'gpu_reset', reset.events[-2].dig('error', 'code')
      assert_equal 2, engine.requests.size
      assert_equal %w[error reset], records(rig).map { |r| r['status'] }
    end
  end

  def test_the_second_failure_is_final
    open(gpus: 1) do |rig, engine|
      2.times { |i| engine.fail(Stale.new('GPU state was reset by another request'), on: i+1) }
      reset = rig.chat(headers: {'X-Request-Id' => 'mine'})
      assert_equal [503, 'gpu_reset', '2'], [reset.code, reset.error['code'], reset['retry-after']]
      assert_match(/\Achatcmpl-\h{24}\z/, reset['x-request-id'])
      assert_equal reset['x-request-id'], reset.error['request_id']
      assert_equal [reset['x-request-id'], 'mine', 'reset', 'gpu_reset'], records(rig).last.values_at('id', 'client_id', 'status', 'requeued')
      2.times { |i| engine.fail(lost, on: i+1) }
      broken = rig.chat
      assert_equal [500, 'Inference failed', broken['x-request-id']], [broken.code, *broken.error.values_at('message', 'request_id')]
      assert_equal 4, engine.requests.size
      assert_match(/#{broken['x-request-id']}: .*Vulkan returned -4/, rig.log)
    end
  end

  # It fails wherever it runs. The GPUs are fine.
  def test_a_request_that_no_gpu_survives_takes_none_out
    open do |rig, *engines|
      engines.each { |engine| engine.fault = ->(seed) { lost if seed == 13 } }
      assert_equal [500]*5, Array.new(5) { rig.chat('poison', seed: 13).code }
      assert_equal %w[ready ready], states(rig)
      # Nor do several such prompts, with no other request in between.
      assert_equal [500]*8, Array.new(8) { |i| rig.chat("poison #{i}", seed: 13).code }
      assert_equal %w[ready ready], states(rig)
      assert_equal 26, [1, 2].sum { |gpu| metric(rig, %(citron_gpu_failures_total{gpu="#{gpu}"})) }
    end
  end

  # The engine's own checks fail the same way on any GPU. Only the request
  # that met one ends; those beside it run again, and the other GPU keeps all
  # it holds.
  def test_a_mistake_of_the_engine_stays_on_its_gpu
    open(parallel: 4, context_size: 32_768) do |rig, *engines|
      engines.each do |engine|
        engine.reply = rig.tokens('one two three four five six seven eight nine ten '*3)
        engine.token_delay = 0.01
        engine.fault = ->(seed) { RuntimeError.new('nonconsecutive draft features') if seed == 13 }
      end
      innocent = Array.new(4) { |i| Thread.new { rig.chat("Hi #{i}", seed: 100+i, max_tokens: 30) } }
      rig.wait_until { engines.sum { |engine| engine.requests.size } == 4 }
      assert_equal 500, rig.chat('poison', seed: 13).code
      assert_equal [200]*4, innocent.map { |t| t.value.code }
      assert_equal [0, 1], engines.map(&:resets).sort
      assert_equal [500]*5, Array.new(5) { |i| rig.chat("poison #{i}", seed: 13).code }
      assert_equal %w[ready ready], states(rig)
      assert_equal [0, 0, 0], ['citron_gpu_failures_total{gpu="1"}', 'citron_gpu_failures_total{gpu="2"}',
                               'citron_requests_requeued_total{cause="gpu_failure"}'].map { |m| metric(rig, m) }
      assert_equal 2, metric(rig, 'citron_requests_requeued_total{cause="gpu_reset"}')
    end
  end

  # Not repeated: the engine's own mistakes, and a load that would fail again.
  def test_what_would_fail_again_does_not_run_again
    open(gpus: 1) do |rig, engine|
      engine.fail(ArgumentError.new('missing checkpoint'))
      assert_equal 500, rig.chat.code
      engine.fail_prepare = Citron::GpuError.new('GPU memory is full')
      assert_equal 500, rig.chat.code
      assert_equal [1, 2], [engine.requests.size, engine.prepared]
      assert_equal 0, metric(rig, 'citron_requests_requeued_total{cause="gpu_failure"}')
    end
  end

  # The other GPU is busy: the request waits for it, and those behind it may
  # use the one it was lost on.
  def test_a_lost_request_waits_for_another_gpu_and_blocks_nobody
    open do |rig, first, second|
      [first, second].each(&:hold)
      busy = [first, second].map do |engine|
        Thread.new { rig.chat }.tap { rig.wait_until { engine.requests.size == 1 } }
      end
      first.fault = ->(_) { first.fault = nil; lost }
      first.release
      assert_equal 200, rig.chat('three').code
      assert busy[0].alive?, 'the lost request did not wait'
      second.release
      assert_equal [200, 200], busy.map { |t| t.value.code }
      assert_equal 2, busy[0].value.json.dig('timings', 'gpu')
    end
  end

  def test_a_dead_gpu_thread_moves_its_requests_to_the_other_gpu
    open(parallel: 2) do |rig, first, _|
      thread = rig.app.replicas[0].slot_scheduler
      first.hold
      clients = Array.new(2) { |i| Thread.new { rig.chat("Hi #{i}") }.tap { sleep 0.05 } }
      step = Object.new
      def step.call = raise('released twice')
      assert_raises(Citron::EngineError) { thread.run(:shared, ->(pause, _) { pause.call(step) }) }
      assert_equal [200, 200], clients.map { |c| c.value.code }
      assert_equal %w[failed ready], states(rig)
      assert_match(/GPU thread citron-gpu1 stopped.*released twice/m, rig.log)
      assert_match(/until the server restarts/, rig.log)
      assert_empty rig.app.send(:retries)
    end
  end

  # Requests that go to one conversation at once, as when a stage fans out:
  # the first takes its slot, and the next goes to the idle GPU.
  def test_a_fan_out_does_not_pile_up_on_the_gpu_that_holds_its_key
    open(parallel: 2) do |rig, *engines|
      engines[1].hold
      other = Thread.new { engines[0].hold; rig.chat('x') } # Takes the first GPU.
      rig.wait_until { engines[0].requests.size == 1 }
      engines[1].release
      assert_equal 2, rig.chat('K', prompt_cache_key: 'K').json.dig('timings', 'gpu')
      engines[0].release
      other.join
      engines.each(&:hold)
      fan = Array.new(2) { Thread.new { rig.chat('K', prompt_cache_key: 'K') } }
      rig.wait_until { engines.sum { |e| e.requests.size } == 4 }
      engines.each(&:release)
      assert_equal [1, 2], fan.map { |t| t.value.json.dig('timings', 'gpu') }.sort
    end
  end

  def test_loading_and_stopping_show_in_health
    gate = Queue.new
    slow = Class.new(Engine) { define_method(:load) { gate.pop if gpu == 2 } }
    ServerRig.open(engine: slow.method(:new), gpu_index: [1, 2], shutdown_grace: 5) do |rig|
      rig.wait_until { states(rig) == %w[ready loading] }
      assert_equal [200, 'loading'], rig.get('/health').then { |r| [r.code, r.json['status']] }
      gate << 1
      rig.wait_until { states(rig) == %w[ready ready] }
      rig.engine.hold
      client = Thread.new { rig.chat }
      rig.wait_until { rig.engine.requests.size == 1 }
      rig.stop
      rig.wait_until { rig.app.closing? }
      assert_equal [503, 'stopping'], rig.get('/health').then { |r| [r.code, r.json['status']] }
      rig.engine.release
      assert_equal 200, client.value.code
    end
  end

  # Everything at once: GPUs that fail and come back, clients that stream,
  # wait, hang up or loop, conversations that move. Every client gets one
  # whole reply or one error, and nothing is left behind.
  def test_nothing_leaks_or_is_answered_twice_under_failures
    seed = (ENV['STRESS_SEED'] || rand(1 << 30)).to_i
    rng, lock = Random.new(seed), Mutex.new
    dice = -> { lock.synchronize { rng.rand } }
    ServerRig.open(engine: Engine.method(:new), gpu_index: [1, 2, 3], parallel: 2, queue_depth: 6, gpu_retry: 0.05) do |rig|
      rig.wait_until { states(rig).none?('loading') }
      app = rig.app
      # As with --looped --loop-on-request.
      app.instance_variable_set(:@looped, true)
      app.instance_variable_set(:@loop_context, 1000)
      rig.engines.each do |engine|
        engine.prefill_delay, engine.token_delay = 0.001, 0.0003
        engine.reply = ->(request) { rig.tokens((1..12).map { |i| " #{request.seed}-#{i}" }.join) }
        engine.fault = ->(_) { lost if dice.call < 0.004 }
      end
      stop = false
      breaker = Thread.new do
        until stop
          engine = rig.engines[(dice.call * 3).floor]
          engine.fail_prepare = engine.fail_load = lost
          sleep 0.05
          engine.fail_prepare = engine.fail_load = nil
          sleep 0.05
        end
      end
      sent, dropped, results = 0, 0, Queue.new
      clients = Array.new(10) do |c|
        Thread.new do
          30.times do |i|
            n = c*1000 + i
            body = {messages: [{role: 'user', content: "Hi #{n}"}], seed: n, prompt_cache_key: "k#{(dice.call * 6).floor}"}
            body[:loop_passes] = 3 if dice.call < 0.2
            body[:stream] = true if dice.call < 0.5
            lock.synchronize { sent += 1 }
            if dice.call < 0.1
              lock.synchronize { dropped += 1 }
              socket = rig.socket('/v1/chat/completions', body)
              sleep dice.call * 0.02
              socket.close
            else
              results << [n, body[:stream], rig.post('/v1/chat/completions', body)]
            end
          end
        end
      end
      clients.each(&:join)
      stop = true
      breaker.join
      kinds = Hash.new(0)
      results.size.times do
        n, stream, response = results.pop
        whole = (1..12).map { |i| " #{n}-#{i}" }.join
        if response.code != 200
          assert_includes [[500, nil], [503, 'queue_full'], [503, 'loop_busy'], [503, 'unavailable'], [503, 'gpu_reset']],
                          [response.code, response.error['code']], "seed #{seed}"
          kinds[response.error['code'] || 'failed'] += 1
        elsif stream
          events = response.events
          assert_equal '[DONE]', events.last
          assert_equal 1, events.count('[DONE]')
          error = events.grep(Hash).find { |e| e['error'] }
          text = streamed(response)
          error ? assert(whole.start_with?(text), "seed #{seed}: #{text.inspect}") : assert_equal(whole, text, "seed #{seed}")
          kinds[error ? 'cut' : 'ok'] += 1
        else
          assert_equal whole, text(response), "seed #{seed}"
          kinds['ok'] += 1
        end
      end
      assert_operator kinds['ok'], :>, 50, "seed #{seed}: #{kinds}"
      # Every GPU is back, and every request has one record (but those that
      # hung up before they were read, or beyond the refusals logged).
      rig.wait_until { states(rig) == %w[ready]*3 }
      idle!(rig)
      ids = records(rig).map { |r| r['id'] }
      assert_equal ids.uniq, ids, "seed #{seed}"
      assert_operator ids.size, :<=, sent
      assert_operator ids.size, :>=, sent - dropped - [metric(rig, 'citron_refusals_total{reason="queue_full"}') +
                                                       metric(rig, 'citron_refusals_total{reason="loop_busy"}') +
                                                       metric(rig, 'citron_refusals_total{reason="unavailable"}') - 60, 0].max
      refute_match(/no free slot/, rig.log, "seed #{seed}")
      refute_match(/no longer retrying/, rig.log)
      rig.engines.each { |engine| engine.fault = nil }
      assert_equal 200, rig.chat.code
      STDERR.puts "stress #{seed}: #{sent} sent, #{dropped} dropped, #{kinds}" if ENV['STRESS_SEED']
    end
  end
end
