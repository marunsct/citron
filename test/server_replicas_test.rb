require 'minitest/autorun'
require 'minitest/mock'
require 'net/http'
require 'stringio'
require_relative '../lib/citron/server'

# One endpoint over two replicas (GPUs), each with one slot, driven through a
# real WEBrick listener. Each replica has its own blocking stand-in cache.
class ServerReplicasTest < Minitest::Test
  class SlowCache
    attr_reader :started
    def initialize
      @started = Queue.new
      @release = Queue.new
    end
    def release(n = 1) = n.times { @release << :go }
    def configuration(*) = :shared
    def prepare(*) = nil
    def released = (@released ||= [])
    def move_out(*args) = (released << args; true)
    def generate(ids, limit, timings:, key: nil, **)
      timings.start_prompt(ids.size, 0)
      @started << key
      @release.pop
      timings.finish_prompt
      yield 1
    end
  end

  def setup
    @stderr, $stderr = $stderr, StringIO.new
    @server = Citron::Server.allocate
    @caches = [SlowCache.new, SlowCache.new]
    @replicas = @caches.each_with_index.map do |cache, i|
      Citron::Replica.new(i, cache, Citron::SlotScheduler.new(1, name: "citron-gpu#{i}"), gpu_index: i)
    end
    @scheduler = Citron::Scheduler.new(slots: [1, 1], depth: 2, poll: 0.01)
    {capacity: 128, name: 'test-model', reasoning: 'off', seed: 1, sampling_options: {}, specials: [],
     scheduler: @scheduler, replicas: @replicas, quantum: 32, model: Struct.new(:path, :metadata).new('/models/test.gguf', {}),
     defaults: Citron::Sampling.new(reasoning: 'off')}.each { |k,v| @server.instance_variable_set(:"@#{k}", v) }
    @http = WEBrick::HTTPServer.new(BindAddress: '127.0.0.1', Port: 0, AccessLog: [], Logger: WEBrick::Log.new(File::NULL))
    @http.mount_proc('/') { |req,res| @server.handle(req,res) }
    @port = @http.config[:Port]
    @thread = Thread.new { @http.start }
    @stubs = [[Citron::Vocab, :tokens, [11,12]], [Citron::Vocab, :piece, 'x']]
    @originals = @stubs.map { |mod,name,value| mod.singleton_class.instance_method(name).tap { mod.define_singleton_method(name) { |*| value } } }
  end

  def teardown
    @caches.each { |c| c.release(10) }
    @http.shutdown
    @thread.join
    @replicas.each { |r| r.slot_scheduler.close }
    $stderr = @stderr
    @stubs.zip(@originals).each { |(mod,name,_),m| mod.define_singleton_method(name, m) }
  end

  def post(**body)
    http = Net::HTTP.new('127.0.0.1', @port)
    http.read_timeout = 5
    req = Net::HTTP::Post.new('/v1/completions', 'Content-Type' => 'application/json')
    req.body = JSON.generate({prompt: 'Hi', max_tokens: 1}.merge(body))
    http.request(req)
  end

  def get(path) = JSON.parse(Net::HTTP.get(URI("http://127.0.0.1:#{@port}#{path}")))

  def wait_until(timeout = 3)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
    until yield
      flunk 'timed out' if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.01
    end
  end

  def test_props_and_metrics_report_the_shared_prompt_cache
    store = Citron::SessionStore.new(ram_mib: 1)
    @server.instance_variable_set(:@store, store)
    store.stats.request(Citron::CacheStats::Outcome.new('parked', 'hit', nil, nil, 0, nil), cached: 7, computed: 3)
    cache = get('/props').fetch('prompt_cache')
    assert_equal({'cached' => 7, 'computed' => 3}, cache['prompt_tokens'])
    assert_equal 1, cache.dig('paths', 'parked')
    assert_equal [0, 1024**2], cache['store'].values_at('parked_entries', 'budget_bytes')
    res = Net::HTTP.get_response(URI("http://127.0.0.1:#{@port}/metrics"))
    assert_equal 'text/plain; version=0.0.4; charset=utf-8', res['Content-Type']
    assert_includes res.body, %(citron_prompt_cache_reason_total{reason="hit"} 1\n)
  ensure
    store&.close
  end

  def test_requests_spread_over_both_gpus_and_run_at_the_same_time
    a = Thread.new { post(prompt_cache_key: 'a') }
    assert_equal 'a', @caches[0].started.pop # First listed GPU wins the tie.
    b = Thread.new { post(prompt_cache_key: 'b') }
    assert_equal 'b', @caches[1].started.pop # The other GPU is less busy.
    c = Thread.new { post(prompt_cache_key: 'c') }
    wait_until { @scheduler.queued == 1 }
    slots = get('/slots')
    assert_equal [[0, true, 0], [1, true, 1]], slots.map { |s| s.values_at('id', 'is_processing', 'gpu') }
    props = get('/props')
    assert_equal 2, props['total_slots']
    assert_equal [[0, 'ready', 1], [1, 'ready', 1]], props['replicas'].map { |r| r.values_at('gpu', 'state', 'processing') }
    # The waiting request takes whichever GPU frees up first.
    @caches[1].release
    assert_equal '200', b.value.code
    assert_equal 'c', @caches[1].started.pop
    @caches.each(&:release)
    assert_equal %w[200 200], [a.value.code, c.value.code]
    assert_equal 1, JSON.parse(c.value.body).dig('timings', 'gpu')
    assert_match(/on GPU 1: queued/, $stderr.string)
  end

  # loop_passes: one looped request per GPU at a time; plain ones pass.
  def test_requests_choose_their_passes_and_each_gpu_loops_one_at_a_time
    @server.instance_variable_set(:@looped, true)
    @server.instance_variable_set(:@loop_context, 100)
    @caches.each { |cache| cache.define_singleton_method(:generate) { |*a, loops: 1, **kw, &b| (@loops ||= []) << loops; super(*a, **kw, &b) } }
    loop_info = {'passes' => [1, 3], 'slots' => 2, 'busy' => 0, 'queued' => 0, 'n_ctx' => 100, 'prefill_batch' => 128}
    assert_equal loop_info, get('/props')['loop']
    assert_equal [1, 3], get('/v1/models')['data'][0]['loop_passes']
    a = Thread.new { post(prompt_cache_key: 'a', loop_passes: 3) }
    @caches[0].started.pop
    b = Thread.new { post(prompt_cache_key: 'b', loop_passes: 3) }
    @caches[1].started.pop
    assert_equal 2, get('/props').dig('loop', 'busy')
    refused = post(prompt_cache_key: 'c', loop_passes: 3)
    assert_equal ['503', '1', 'loop_busy'], [refused.code, refused['Retry-After'], JSON.parse(refused.body).dig('error', 'code')]
    assert_includes Net::HTTP.get(URI("http://127.0.0.1:#{@port}/metrics")), %(citron_loop_slots{state="busy"} 2\n)
    @caches.each(&:release)
    assert_equal [3, 3], [a, b].map { |t| JSON.parse(t.value.body).dig('timings', 'loop_passes') }
    c = Thread.new { post(prompt_cache_key: 'a') }
    @caches[0].started.pop
    @caches[0].release
    assert_equal 1, JSON.parse(c.value.body).dig('timings', 'loop_passes')
    assert_equal [[3, 1], [3]], @caches.map { |cache| cache.instance_variable_get(:@loops) }
    assert_equal 0, get('/props').dig('loop', 'busy')
    assert_match(/, 3 passes/, $stderr.string)
  end

  def test_a_looped_request_that_finds_the_queue_full_gives_its_place_back
    @server.instance_variable_set(:@looped, true)
    @server.instance_variable_set(:@loop_context, 100)
    @scheduler.stub(:enqueue, ->(**) { raise Citron::Scheduler::Full, 'full' }) do
      3.times { assert_equal 'queue_full', JSON.parse(post(loop_passes: 3).body).dig('error', 'code') }
    end
    assert_equal 0, get('/props').dig('loop', 'busy')
  end

  def test_requests_wait_for_a_replica_that_is_still_loading
    @replicas.each { |r| r.instance_variable_set(:@state, :loading) }
    a = Thread.new { post(prompt_cache_key: 'a') }
    wait_until { @scheduler.position(@scheduler.instance_variable_get(:@waiting).first) == 0 }
    sleep 0.05
    assert @caches.all? { |c| c.started.empty? }
    @replicas[1].instance_variable_set(:@state, :ready)
    @scheduler.changed
    assert_equal 'a', @caches[1].started.pop
    @caches[1].release
    assert_equal '200', a.value.code
  end

  def test_no_replica_left_answers_503
    @scheduler.disable(0)
    @scheduler.disable(1)
    res = post
    assert_equal ['503', 'unavailable'], [res.code, JSON.parse(res.body).dig('error', 'code')]
  end
  def test_startup_loads_in_order_and_skips_a_replica_that_fails
    order = []
    @caches.each_with_index do |cache, i|
      cache.define_singleton_method(:load) { order << i; raise 'out of device memory' if i == 0 }
    end
    @replicas.each { |r| r.instance_variable_set(:@state, :loading) }
    @server.load_replicas
    assert_equal [0, 1], order
    assert_equal %i[failed ready], @replicas.map(&:state)
    assert_match(/GPU 0: failed to load, serving without it: out of device memory/, $stderr.string)
    a = Thread.new { post(prompt_cache_key: 'a') }
    assert_equal 'a', @caches[1].started.pop
    @caches[1].release
    assert_equal '200', a.value.code
    assert_equal 0, @scheduler.queued
  end
  def test_a_planned_move_parks_the_conversation_on_its_home_gpu_first
    plan = Citron::Router::Plan.new(1, 0, 2, 'K', 100)
    router = Object.new
    router.define_singleton_method(:plan) { |free, request| (@requests ||= []) << request; plan }
    %i[claim_home release_home check picky?].each { |name| router.define_singleton_method(name) { |_| nil } }
    @server.instance_variable_set(:@router, router)
    a = Thread.new { post(prompt_cache_key: 'K') }
    assert_equal 'K', @caches[1].started.pop
    assert_equal [[2, 'K', 100]], @caches[0].released
    @caches[1].release
    assert_equal '200', a.value.code
    request = router.instance_variable_get(:@requests).last
    # Keyed requests carry the prefix chain too: agents sharing a key keep a branch each.
    assert_equal ['K', true], request.to_a.values_at(0, 2)
    assert_kind_of Array, request.chain
    assert_match(/GPU 0: parked 100-token conversation for another GPU/, $stderr.string)
  end
end
