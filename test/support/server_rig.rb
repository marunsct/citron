require 'json'
require 'net/http'
require 'socket'
require 'stringio'
require_relative '../../lib/citron/server'
require_relative 'fake_engine'

# The real server on a loopback port: Server.listen with its options, queue,
# router, GPU threads and HTTP listener, over a FakeEngine for each GPU and
# the vocabulary that comes with llama.cpp.
#
#   ServerRig.open(parallel: 2) do |rig|
#     rig.engine.reply = rig.tokens('Thinking.</think>Hello.')
#     rig.chat('Hi')            # => the parsed reply
#   end
class ServerRig
  VOCAB = File.expand_path('../../deps/llama.cpp/models/ggml-vocab-qwen35.gguf', __dir__)
  # That vocabulary spells Qwen4's tags with several tokens. Three of its
  # padding tokens stand for them in scripted replies.
  TAGS = {'</think>' => 151_933, '<tool_call>' => 151_934, '</tool_call>' => 151_935}.freeze

  Response = Struct.new(:code, :headers, :body) do
    def json = JSON.parse(body)
    def [](name) = headers[name]
    # The events of a streamed reply; [DONE] as a string.
    def events = body.scan(/^data: (.*)$/).flatten.map { |data| data == '[DONE]' ? data : JSON.parse(data) }
    def error = json.fetch('error')
  end

  def self.open(**options)
    rig = new(**options)
    yield rig
  ensure
    rig&.close
  end

  # llama.cpp describes each vocabulary it loads on the process's stderr.
  def self.quietly
    kept = STDERR.dup
    STDERR.reopen(File::NULL)
    yield
  ensure
    STDERR.reopen(kept)
    kept.close
  end

  attr_reader :app, :http, :port, :engines, :model

  # options: those of Server.new. engine: makes the engine of a replica.
  # setup: called with each engine before the server uses it.
  def initialize(engine: FakeEngine.method(:new), setup: nil, context_size: 8192, reasoning: 'off', model_id: 'rig', **options)
    @model, @engines = model_id, []
    @stderr, $stderr = $stderr, StringIO.new
    @log = $stderr
    make = lambda do |*args|
      engine.call(*args).tap do |made|
        setup&.call(made)
        @engines << made
      end
    end
    ready = Queue.new
    @thread = Thread.new do
      Citron::Server.listen(VOCAB, port: 0, engine: make, context_size: context_size, reasoning: reasoning, model_id: model_id,
                            seed: 1, **options) do |http, app|
        app.instance_variable_set(:@end_thinking, TAGS['</think>'])
        app.instance_variable_set(:@tool_start, TAGS['<tool_call>'])
        app.instance_variable_set(:@tool_end, TAGS['</tool_call>'])
        ready << [http, app]
      end
    rescue Exception => e
      ready << e
    end
    @http, @app = ServerRig.quietly { ready.pop }
    raise @http if @http.is_a?(Exception)
    @port = @http.config[:Port]
    wait_until { @http.status == :Running }
  rescue Exception
    $stderr = @stderr
    raise
  end

  def engine = @engines.first
  def log = @log.string

  # What the server does on SIGTERM, without waiting for it.
  def stop = @app.stop(@http)
  def stopped?(seconds = 10) = !!@thread.join(seconds)

  def close
    @engines.each { |engine| engine.release if engine.respond_to?(:release) }
    @http.shutdown
    @thread.join
  ensure
    $stderr = @stderr
  end

  # The tokens of a scripted reply; TAGS become their one token.
  def tokens(text)
    text.split(Regexp.union(TAGS.keys).then { |tags| /(#{tags})/ }).flat_map do |part|
      TAGS.key?(part) ? [TAGS[part]] : part.empty? ? [] : Citron::Vocab.tokens(@app.instance_variable_get(:@vocab), part, false, false)
    end
  end

  def get(path, headers = {}) = request(Net::HTTP::Get.new(path, headers))

  def post(path, body, headers = {})
    request(Net::HTTP::Post.new(path, {'Content-Type' => 'application/json'}.merge(headers)).tap do |req|
      req.body = body.is_a?(String) ? body : JSON.generate(body)
    end)
  end

  # POST /v1/chat/completions with one user message (or body[:messages]).
  def chat(text = 'Hi', headers: {}, **body)
    post('/v1/chat/completions', {messages: [{role: 'user', content: text}]}.merge(body), headers)
  end

  # A bare socket that sent a request, for clients that hang up.
  def socket(path, body)
    text = JSON.generate(body)
    TCPSocket.new('127.0.0.1', @port).tap do |sock|
      sock.write("POST #{path} HTTP/1.1\r\nHost: rig\r\nContent-Type: application/json\r\nContent-Length: #{text.bytesize}\r\n\r\n#{text}")
    end
  end

  def wait_until(seconds = 5)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + seconds
    until (value = yield)
      raise "timed out\n#{log}" if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.005
    end
    value
  end

  private

  def request(req)
    http = Net::HTTP.new('127.0.0.1', @port)
    http.read_timeout = 15
    res = http.request(req)
    Response.new(res.code.to_i, res.each_header.to_h, res.body.to_s.dup.force_encoding('UTF-8'))
  end
end
