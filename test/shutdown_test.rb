require 'minitest/autorun'
require 'net/http'
require 'stringio'
require_relative '../lib/citron/server'

# Server#stop as a signal calls it: queued requests leave at once with 503,
# running ones get the grace period and are then cancelled at a pause point,
# and the listener stops in seconds rather than after the longest request.
class ShutdownTest < Minitest::Test
  # Generates until released, giving up the GPU at a pause point every few ms.
  class PausingCache
    attr_reader :cached_tokens, :started, :stopped
    def initialize
      @cached_tokens = 0
      @started = Queue.new
      @stopped = Queue.new
      @done = false
    end
    def release! = @done = true
    def configuration(*) = :shared
    def prepare(*) = nil
    def generate(ids, limit, timings:, pause:, key: nil, **)
      timings.start_prompt(ids.size, 0)
      @started << key
      timings.finish_prompt
      begin
        until @done
          pause.call
          sleep 0.005
        end
      rescue Exception => e
        @stopped << e.class
        raise
      end
      yield 1
    end
  end

  def setup
    @stderr, $stderr = $stderr, StringIO.new
    @server = Citron::Server.allocate
    {capacity: 128, name: 'test-model', reasoning: 'off', seed: 1, sampling_options: {}, specials: [],
     scheduler: Citron::Scheduler.new(depth: 2, poll: 0.01), slot_scheduler: Citron::SlotScheduler.new(1), quantum: 32,
     shutdown_grace: 0.2}.each { |k,v| @server.instance_variable_set(:"@#{k}", v) }
    @cache = PausingCache.new
    @server.instance_variable_set(:@cache, @cache)
    @http = WEBrick::HTTPServer.new(BindAddress: '127.0.0.1', Port: 0, AccessLog: [], Logger: WEBrick::Log.new(File::NULL))
    @http.mount_proc('/') { |req,res| @server.handle(req,res) }
    @port = @http.config[:Port]
    @thread = Thread.new { @http.start }
    @stubs = [[Citron::Vocab, :tokens, [11,12]], [Citron::Vocab, :piece, 'x']]
    @originals = @stubs.map { |mod,name,value| mod.singleton_class.instance_method(name).tap { mod.define_singleton_method(name) { |*| value } } }
  end

  def teardown
    @cache.release!
    @http.shutdown
    @thread.join
    @server.instance_variable_get(:@slot_scheduler).close
    $stderr = @stderr
    @stubs.zip(@originals).each { |(mod,name,_),m| mod.define_singleton_method(name, m) }
  end

  def post(**body)
    http = Net::HTTP.new('127.0.0.1', @port)
    http.read_timeout = 10
    req = Net::HTTP::Post.new('/v1/completions', 'Content-Type' => 'application/json')
    req.body = JSON.generate({prompt: 'Hi', max_tokens: 1}.merge(body))
    http.request(req)
  end

  def scheduler = @server.instance_variable_get(:@scheduler)

  def wait_until(timeout = 3)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
    until yield
      flunk 'timed out' if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.01
    end
  end

  def test_stop_sends_queued_requests_away_and_cancels_running_ones_after_the_grace
    results = {}
    running = Thread.new { results[:running] = post(prompt_cache_key: 'a', stream: true) }
    assert_equal 'a', @cache.started.pop
    queued = Thread.new { results[:queued] = post(prompt_cache_key: 'b') }
    wait_until { scheduler.queued == 1 }

    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    @server.stop(@http)
    @thread.join(10) or flunk 'the listener did not stop'
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    [running, queued].each(&:join)

    assert_operator elapsed, :<, 3
    assert_equal Citron::PromptCache::Cancelled, @cache.stopped.pop
    assert_equal '503', results[:queued].code
    assert_equal 'shutting_down', JSON.parse(results[:queued].body).dig('error', 'code')
    # The stream had started: it ends with an error event and [DONE].
    assert_equal '200', results[:running].code
    assert_includes results[:running].body, '"code":"shutting_down"'
    assert results[:running].body.end_with?("data: [DONE]\n\n")
    assert_match(/stopping: 1 running and 1 queued requests/, $stderr.string)
    assert_match(/cancelled 1 requests/, $stderr.string)
    # Nothing new is admitted.
    assert_raises(Citron::Scheduler::Closed) { scheduler.enqueue }
  end

  def test_a_request_that_finishes_within_the_grace_is_not_cancelled
    @server.instance_variable_set(:@shutdown_grace, 5)
    result = nil
    client = Thread.new { result = post(prompt_cache_key: 'a') }
    assert_equal 'a', @cache.started.pop
    @server.stop(@http)
    sleep 0.1
    @cache.release!
    @thread.join(10) or flunk 'the listener did not stop'
    client.join
    assert_equal '200', result.code
    assert_equal 'x', JSON.parse(result.body).dig('choices', 0, 'text')
    refute_match(/cancelled/, $stderr.string)
  end
end
