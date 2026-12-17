require 'minitest/autorun'
require 'net/http'
require 'socket'
require 'stringio'
require_relative '../lib/citron/server'

# Drives a real WEBrick listener with a stand-in prompt cache whose generation
# blocks until the test releases it, as a long GPU request would.
class ServerQueueTest < Minitest::Test
  class SlowCache
    attr_reader :cached_tokens, :started
    def initialize
      @cached_tokens = 0
      @started = Queue.new
      @release = Queue.new
    end
    def release(n = 1) = n.times { @release << :go }
    def configuration(*) = :shared
    def prepare(*) = nil
    def generate(ids, limit, timings:, key: nil, **)
      timings.start_prompt(ids.size, 0)
      @started << key
      @release.pop
      timings.finish_prompt
      yield 1
    end
  end

  def setup
    @stderr, $stderr = $stderr, StringIO.new # Request logs
    @server = Citron::Server.allocate
    {capacity: 128, name: 'test-model', reasoning: 'off', seed: 1, sampling_options: {}, specials: [],
     scheduler: Citron::Scheduler.new(depth: 2, poll: 0.01), slot_scheduler: Citron::SlotScheduler.new(1), quantum: 32}.each { |k,v| @server.instance_variable_set(:"@#{k}", v) }
    @cache = SlowCache.new
    @server.instance_variable_set(:@cache, @cache)
    @http = WEBrick::HTTPServer.new(BindAddress: '127.0.0.1', Port: 0, AccessLog: [], Logger: WEBrick::Log.new(File::NULL))
    @http.mount_proc('/') { |req,res| @server.handle(req,res) }
    @port = @http.config[:Port]
    @thread = Thread.new { @http.start }
    @stubs = [[Citron::Vocab, :tokens, [11,12]], [Citron::Vocab, :piece, 'x']]
    @originals = @stubs.map { |mod,name,value| mod.singleton_class.instance_method(name).tap { mod.define_singleton_method(name) { |*| value } } }
  end

  def teardown
    @cache.release(10)
    @http.shutdown
    @thread.join
    @server.instance_variable_get(:@slot_scheduler).close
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

  def wait_until(timeout = 3)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
    until yield
      flunk 'timed out' if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.01
    end
  end

  def scheduler = @server.instance_variable_get(:@scheduler)

  def test_concurrent_requests_run_in_order_and_overflow_gets_503
    results = {}
    first = Thread.new { results[:a] = post(prompt_cache_key: 'a') }
    assert_equal 'a', @cache.started.pop
    waiting = %w[b c].map do |key|
      t = Thread.new { results[key.to_sym] = post(prompt_cache_key: key) }
      wait_until { scheduler.queued == (key == 'b' ? 1 : 2) }
      t
    end
    # /health and /slots answer while a request holds the GPU.
    health = Net::HTTP.get_response(URI("http://127.0.0.1:#{@port}/health"))
    assert_equal '200', health.code
    slots = JSON.parse(Net::HTTP.get(URI("http://127.0.0.1:#{@port}/slots")))
    assert_equal [true, 2], [slots[0]['is_processing'], slots[0]['n_queued']]
    full = post(prompt_cache_key: 'd')
    assert_equal '503', full.code
    assert_equal '1', full['Retry-After']
    assert_equal 'queue_full', JSON.parse(full.body).dig('error', 'code')
    started = []
    3.times do
      @cache.release
      started << @cache.started.pop unless started.size == 2
    end
    [first, *waiting].each(&:join)
    assert_equal %w[b c], started
    assert_equal %w[200 200 200], results.values_at(:a, :b, :c).map(&:code)
    assert_operator JSON.parse(results[:c].body).dig('timings', 'queue_ms'), :>, 0
  end

  def test_stream_reports_position_and_a_dropped_client_leaves_the_queue
    Thread.new { post(prompt_cache_key: 'a') }
    assert_equal 'a', @cache.started.pop
    sock = TCPSocket.new('127.0.0.1', @port)
    body = JSON.generate(prompt: 'Hi', max_tokens: 1, stream: true, return_progress: true, prompt_cache_key: 'gone')
    sock.write("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: #{body.bytesize}\r\n\r\n#{body}")
    seen = +''
    seen << sock.readpartial(4096) until seen.include?('queue_position')
    event = JSON.parse(seen[/^data: (\{.*"queue_position".*\})$/, 1])
    assert_equal 0, event['queue_position']
    assert_equal 1, scheduler.queued
    sock.close
    wait_until { scheduler.queued.zero? }
    # The next request runs right after the active one; the dropped one never starts.
    after = Thread.new { post(prompt_cache_key: 'next') }
    wait_until { scheduler.queued == 1 }
    @cache.release
    assert_equal 'next', @cache.started.pop
    @cache.release
    assert_equal '200', after.value.code
  end

  def test_waiting_non_streaming_client_that_disconnects_is_dropped
    Thread.new { post(prompt_cache_key: 'a') }
    assert_equal 'a', @cache.started.pop
    sock = TCPSocket.new('127.0.0.1', @port)
    body = JSON.generate(prompt: 'Hi', max_tokens: 1, prompt_cache_key: 'gone')
    sock.write("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: #{body.bytesize}\r\n\r\n#{body}")
    wait_until { scheduler.queued == 1 }
    sock.close
    wait_until { scheduler.queued.zero? }
    @cache.release
    after = Thread.new { post(prompt_cache_key: 'next') }
    assert_equal 'next', @cache.started.pop
    @cache.release
    assert_equal '200', after.value.code
  end

  # return_progress (sent by the built-in web chat) once made every request
  # fail with "Inference failed": progress events reached a three-argument
  # deliver lambda with two arguments.
  def test_stream_with_return_progress_reports_prefill_and_text
    @cache.release
    res = post(stream: true, return_progress: true, prompt_cache_key: 'p')
    assert_equal '200', res.code
    events = res.body.scan(/^data: (.*)$/).flatten
    assert_equal '[DONE]', events.pop
    events = events.map { |e| JSON.parse(e) }
    refute events.any? { |e| e['error'] }, res.body
    progress = events.filter_map { |e| e['prompt_progress'] }
    refute_empty progress
    assert_equal({'total' => 2, 'cache' => 0, 'processed' => 2}, progress.last.slice('total', 'cache', 'processed'))
    assert_equal 'x', events.map { |e| e.dig('choices', 0, 'text') }.join
    assert_equal 'length', events.last.dig('choices', 0, 'finish_reason')
  end

  def test_non_streaming_with_return_progress_returns_text
    @cache.release
    res = post(return_progress: true, prompt_cache_key: 'p')
    assert_equal '200', res.code
    body = JSON.parse(res.body)
    assert_equal 'x', body.dig('choices', 0, 'text')
    assert_equal 2, body.dig('timings', 'prompt_n')
  end

  def test_chat_stream_with_return_progress_reports_prefill_and_content
    @stubs << [Citron::Chat, :tokens, [11,12]]
    @originals << Citron::Chat.singleton_class.instance_method(:tokens).tap { Citron::Chat.define_singleton_method(:tokens) { |*| [11,12] } }
    @cache.release
    http = Net::HTTP.new('127.0.0.1', @port)
    http.read_timeout = 5
    req = Net::HTTP::Post.new('/v1/chat/completions', 'Content-Type' => 'application/json')
    req.body = JSON.generate(messages: [{role: 'user', content: 'Hi'}], max_tokens: 1, stream: true, return_progress: true)
    res = http.request(req)
    assert_equal '200', res.code
    events = res.body.scan(/^data: (\{.*\})$/).flatten.map { |e| JSON.parse(e) }
    refute events.any? { |e| e['error'] }, res.body
    refute_empty events.filter_map { |e| e['prompt_progress'] }
    assert_equal 'x', events.filter_map { |e| e.dig('choices', 0, 'delta', 'content') }.join
  end
end
