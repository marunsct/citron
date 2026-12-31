require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/replica'
require_relative '../lib/citron/router'
require_relative '../lib/citron/scheduler'
require_relative '../lib/citron/slot_scheduler'

class ReplicaTest < Minitest::Test
  class LoadingCache
    attr_reader :loaded_on
    def initialize(error = nil) = @error = error
    def configuration(*) = :shared
    def load
      raise @error if @error
      @loaded_on = Thread.current.name
    end
    def close = nil
  end

  def setup = (@stderr, $stderr = $stderr, StringIO.new)
  def teardown = ($stderr = @stderr)

  def replica(index, state: :ready) = Citron::Replica.new(index, nil, Citron::SlotScheduler.new(2), gpu_index: index, state: state)

  def test_router_prefers_the_less_busy_ready_replica_then_the_first_listed
    replicas = [replica(0), replica(1), replica(2, state: :loading)]
    router = Citron::Router.new(replicas)
    assert_equal 1, router.choose([[0, 2], [1, 1], [2, 0]])
    assert_equal 0, router.choose([[0, 1], [1, 1]])
    assert_equal 1, router.choose([[1, 1], [2, 0]])
    assert_nil router.choose([[2, 0]])
  ensure
    replicas&.each { |r| r.slot_scheduler.close }
  end

  # Agents sharing a key keep a branch each, maybe on different GPUs: the
  # request goes to the branch its prompt continues.
  def test_router_sends_a_keyed_request_to_the_branch_it_continues
    replicas = [replica(0), replica(1)]
    main = (1..640).to_a
    sub = (1000..1640).to_a
    resident = ->(slot, tokens) { Citron::PromptCache::Resident.new(slot, 'S', tokens.size, Citron::PromptCache.chain(tokens), false) }
    replicas[0].define_singleton_method(:residents) { [resident.(0, main)] }
    replicas[1].define_singleton_method(:residents) { [resident.(0, sub)] }
    router = Citron::Router.new(replicas)
    ask = ->(ids) { router.choose([[0, 0], [1, 0]], Citron::Router::Request.new('S', Citron::PromptCache.chain(ids), true)) }
    assert_equal 0, ask.(main + [1])
    assert_equal 1, ask.(sub + [1])
  ensure
    replicas&.each { |r| r.slot_scheduler.close }
  end

  # A looped request goes where its conversation is, else where no other
  # looped conversation has to make way, and never beside a running one.
  def test_router_gives_each_gpu_one_looped_request
    replicas = [replica(0), replica(1)]
    held = [Citron::PromptCache::Resident.new(1, "S\0loop3", 500, [], false, 3)]
    replicas[0].define_singleton_method(:residents) { held }
    router = Citron::Router.new(replicas)
    ask = ->(key, loops) { router.choose([[0, 0], [1, 0]], Citron::Router::Request.new(key, nil, true, loops)) }
    assert_equal 0, ask.("S\0loop3", 3)
    assert_equal 1, ask.("T\0loop3", 3)
    assert_equal 0, ask.('T', 1)
    a, b = router.admit_loop, router.admit_loop
    assert a && b
    assert_nil router.admit_loop
    router.start_loop(a)
    router.begin_loop(a, 1)
    assert_equal 0, ask.("T\0loop3", 3)
    assert_nil router.choose([[1, 0]], Citron::Router::Request.new("T\0loop3", nil, true, 3))
    router.end_loop(a)
    router.end_loop(a)
    assert_equal 1, router.looping
    # A place whose request never started is free again after a while.
    b.at -= Citron::Router::CLAIM_TIMEOUT + 1
    assert router.admit_loop && router.admit_loop
    assert_equal 2, router.looping
  ensure
    replicas&.each { |r| r.slot_scheduler.close }
  end

  def test_load_records_graphs_on_the_gpu_thread
    cache = LoadingCache.new
    r = Citron::Replica.new(0, cache, Citron::SlotScheduler.new(1, name: 'citron-gpu3'), gpu_index: 3, state: :loading)
    refute r.ready?
    assert r.load
    assert r.ready?
    assert_equal 'citron-gpu3', cache.loaded_on
    assert_match(/GPU 3: ready/, $stderr.string)
    r.close
  end

  def test_failed_load_marks_the_replica_failed
    r = Citron::Replica.new(1, LoadingCache.new(Citron::GpuError.new('Vulkan returned -2')), Citron::SlotScheduler.new(1), gpu_index: 1, state: :loading)
    refute r.load
    assert r.failed?
    assert_match(/Vulkan returned -2/, r.error.message)
    assert_equal({gpu: 1, state: :failed, slots: 1}, r.to_h)
    r.close
  end

  # Fails or answers as each request says: an error, or :ok.
  class ScriptedCache
    attr_accessor :fail_prepare
    def configuration(*) = :shared
    def prepare(*) = @fail_prepare && raise(@fail_prepare)
    def load = nil
    def move_out(*) = raise(Citron::GpuError, 'Vulkan returned -4')
    def close = nil
  end

  def scripted(**options)
    r = Citron::Replica.new(0, ScriptedCache.new, Citron::SlotScheduler.new(2), gpu_index: 1, **options)
    @downs = downs = []
    r.on_failed = ->(replica) { downs << replica.error }
    yield r
  ensure
    r&.close
  end

  # ids: the prompt. outcome: an error to raise on the GPU, or the reply.
  def ask(replica, ids, outcome)
    replica.run(nil, ids, ->(_, _) { outcome.is_a?(Exception) ? raise(outcome) : outcome })
  rescue StandardError => e
    e
  end

  def test_failures_in_a_row_take_a_gpu_out_of_service
    scripted do |r|
      lost = -> { Citron::GpuError.new('Vulkan returned -4') }
      2.times { |i| ask(r, [i], lost.call) }
      assert r.ready? && r.suspect?
      assert_equal :fine, ask(r, [9], :fine)
      refute r.suspect?
      2.times { |i| ask(r, [i], lost.call) }
      assert r.ready?
      assert_equal 'Vulkan returned -4', ask(r, [2], lost.call).message
      assert r.failed? && r.retryable?
      assert_equal ['Vulkan returned -4'], @downs.map(&:message)
      assert_equal 5, r.failures
      assert_match(/GPU 1: OUT OF SERVICE after 3 failures in a row/, $stderr.string)
      # A request that was already on its way is sent back.
      assert_kind_of Citron::PromptCache::Stale, ask(r, [4], :fine)
      assert r.load
      assert_equal [true, false, nil], [r.ready?, r.suspect?, r.error]
      assert_equal :fine, ask(r, [4], :fine)
    end
  end

  def test_what_is_not_the_gpus_fault_does_not_count
    scripted(fail_after: 1) do |r|
      errors = [ArgumentError, KeyError, IOError, Citron::RequestError, Citron::PromptCache::Stale, Citron::PromptCache::Cancelled,
                Citron::Scheduler::Cancelled, Citron::PromptCache::LoopBusy, Errno::ENOSPC, RuntimeError].map(&:new)
      errors.each_with_index { |e, i| assert_same e, ask(r, [i], e) }
      # Nor is what the client's side raises.
      assert_raises(RuntimeError) { r.run(nil, [1], ->(_, out) { out.call(1) }) { |_| raise 'the socket broke' } }
      assert_equal [true, 0], [r.ready?, r.failures]
      # But anything that keeps the graphs from being recorded is.
      r.cache.fail_prepare = ArgumentError.new('no such GPU')
      assert_kind_of Citron::Replica::PrepareFailed, ask(r, [1], :fine)
      assert r.failed?
    end
    scripted(fail_after: 0) do |r|
      5.times { |i| ask(r, [i], Citron::GpuError.new('lost')) }
      assert_equal [true, 5], [r.ready?, r.failures]
    end
  end

  # A reply that kept no format was computed all the same.
  def test_a_reply_refused_at_its_end_is_a_working_gpu
    scripted do |r|
      2.times { |i| ask(r, [i], Citron::GpuError.new('Vulkan returned -4')) }
      ask(r, [5], Citron::RequestError.new('no such JSON', code: 'guided_output_failed', status: 500))
      refute r.suspect?
      2.times { |i| ask(r, [i], Citron::GpuError.new('Vulkan returned -4')) }
      assert r.ready?
    end
  end

  # One bad step fails every request in it with the same error.
  def test_one_failed_step_is_one_failure
    scripted(fail_after: 2) do |r|
      e = Citron::GpuError.new('Vulkan returned -4')
      4.times { |i| ask(r, [i], e) }
      assert_equal [true, 1], [r.ready?, r.failures]
      ask(r, [5], Citron::GpuError.new('Vulkan returned -4'))
      assert r.failed?
    end
  end

  # Or one prompt that no GPU survives would take them all out.
  def test_one_request_sent_again_and_again_counts_once
    scripted do |r|
      6.times { ask(r, [1, 2], Citron::GpuError.new('ring timeout')) }
      assert_equal [true, 6], [r.ready?, r.failures]
      r.cache.fail_prepare = Citron::GpuError.new('GPU memory is full')
      2.times { ask(r, [1, 2], :fine) }
      assert r.failed?
    end
  end

  # Its first failure counted against the GPU until the second one, elsewhere,
  # showed whose fault it was.
  def test_a_prompt_that_fails_on_two_gpus_counts_for_neither
    lost = -> { Citron::GpuError.new('Vulkan returned -4') }
    again = ->(r, ids, on, error) { r.run(nil, ids, ->(_, _) { raise error }, failed_on: on) rescue $! }
    scripted do |a|
      scripted do |b|
        10.times do |i|
          ask(a, [i], lost.call)
          assert a.suspect?
          again.call(b, [i], a, lost.call)
        end
        assert_equal [true, true, false, false], [a.ready?, b.ready?, a.suspect?, b.suspect?]
        assert_equal 10, b.failures
        # Sent once more, it counts no more on either.
        5.times { |i| [a, b].each { |r| ask(r, [i], lost.call) } }
        refute a.suspect? || b.suspect?
        # A failure on the same GPU, or of another kind, absolves nobody.
        again.call(b, [50], b, lost.call)
        assert b.suspect?
        b.cache.fail_prepare = Citron::GpuError.new('GPU memory is full')
        2.times { again.call(b, [0], a, lost.call) }
        assert b.failed?
      end
    end
  end

  # Nobody waits for it, so no request would tell.
  def test_a_failure_of_background_work_counts
    failures = [Citron::GpuError.new('Vulkan returned -4'), RuntimeError.new('no such row'), IOError.new('disk')]
    scheduler = Citron::SlotScheduler.new(1, idle: -> { (e = failures.shift) ? raise(e) : false })
    r = Citron::Replica.new(0, ScriptedCache.new, scheduler)
    3.times { |i| ask(r, [i], :fine) }
    Thread.pass until failures.empty?
    assert_equal :fine, ask(r, [4], :fine)
    assert_operator r.failures, :<=, 1
  ensure
    r&.close
  end

  # Resumed while #unload waits for the GPU thread.
  def test_unloading_looks_again_before_it_starts
    scripted do |r|
      unloads = 0
      r.cache.define_singleton_method(:unload) { unloads += 1; [0, 0] }
      gate, started = Queue.new, Queue.new
      busy = Thread.new { r.run(nil, [1], ->(_, _) { started << 1; gate.pop; :fine }) }
      started.pop
      assert r.drain
      refute r.in_service?
      unloading = Thread.new { r.unload }
      Thread.pass until r.slot_scheduler.queued == 1
      assert r.resume
      gate << 1
      assert_equal [:fine, false, 0], [busy.value, unloading.value, unloads]
      assert r.load
      assert r.ready?
      assert r.drain && r.unload
      assert_equal [true, 1], [r.drained?, unloads]
      refute r.load
      assert_equal :draining, r.tap(&:resume).tap(&:drain).state
    end
  end

  # The retry thread begins to load a GPU just before somebody drains it.
  def test_a_load_that_a_drain_overtakes_does_nothing
    cache = LoadingCache.new
    cache.define_singleton_method(:unload) { [0, 0] }
    r = Citron::Replica.new(0, cache, Citron::SlotScheduler.new(2), gpu_index: 0, state: :failed)
    passed, drained = Queue.new, Queue.new
    cache.define_singleton_method(:configuration) do |*|
      if Thread.current.name == 'retry'
        passed << true
        drained.pop
      end
      :shared
    end
    loading = Thread.new do
      Thread.current.name = 'retry'
      r.load
    end
    passed.pop
    assert r.drain
    assert r.unload
    drained << true
    refute loading.value
    assert_equal [:drained, nil], [r.state, cache.loaded_on]
    assert r.resume
    assert r.load
    refute_nil cache.loaded_on
  ensure
    r&.close
  end

  def test_a_dead_gpu_thread_fails_its_replica_for_good
    scripted do |r|
      step = Object.new
      def step.call = raise('step failed')
      assert_kind_of Citron::EngineError, (r.run(nil, [1], ->(pause, _) { pause.call(step) }) rescue $!)
      assert_equal [true, false, 1], [r.failed?, r.retryable?, @downs.size]
      refute r.load
      assert r.failed?
    end
  end

  def test_a_failed_move_keeps_the_conversation_and_counts
    scripted do |r|
      refute r.release(0, 'k', 10)
      assert_equal [true, true, 1], [r.ready?, r.suspect?, r.failures]
    end
  end

  def test_router_breaks_ties_away_from_a_gpu_that_just_failed
    scripted do |a|
      b = replica(1)
      router = Citron::Router.new([a, b])
      assert_equal 0, router.choose([[0, 1], [1, 1]])
      ask(a, [1], Citron::GpuError.new('lost'))
      assert_equal 1, router.choose([[0, 1], [1, 1]])
      assert_equal 0, router.choose([[0, 0], [1, 1]])
    ensure
      b&.slot_scheduler&.close
    end
  end

  # Between a request's start and the moment its GPU reports the slot busy.
  def test_router_sends_one_request_at_a_time_home
    replicas = [replica(0), replica(1)]
    replicas[1].define_singleton_method(:residents) { [Citron::PromptCache::Resident.new(0, 'K', 100, [], false)] }
    router = Citron::Router.new(replicas)
    plan = -> { router.plan([[0, 0], [1, 1]], Citron::Router::Request.new('K', nil, true)) }
    first = plan.call
    assert_equal [1, nil, [1, 0]], [first.replica, first.move_from, first.home]
    router.claim_home(first)
    second = plan.call
    assert_equal [0, nil, nil], [second.replica, second.move_from, second.home]
    router.claim_home(second) # It has no home to claim.
    2.times { router.release_home(second) }
    assert_equal 0, plan.call.replica
    2.times { router.release_home(first) }
    assert_equal 1, plan.call.replica
  ensure
    replicas&.each { |r| r.slot_scheduler.close }
  end
end
