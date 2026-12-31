require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/replica'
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
    r = Citron::Replica.new(1, LoadingCache.new(RuntimeError.new('Vulkan returned -2')), Citron::SlotScheduler.new(1), gpu_index: 1, state: :loading)
    refute r.load
    assert r.failed?
    assert_match(/Vulkan returned -2/, r.error.message)
    assert_equal({gpu: 1, state: :failed, slots: 1}, r.to_h)
    r.close
  end
end
