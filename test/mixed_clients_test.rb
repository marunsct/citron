require 'minitest/autorun'
require_relative 'support/api_clients'
require_relative 'support/server_rig'

# Everything at once: Claude Code, Codex and chat clients with a key, on two
# GPUs with different slots, one of which fails now and then while somebody
# takes them out of service and brings them back. Each client gets its own
# reply or an error it understands, each request has one record that agrees
# with what its client saw, and nothing is left behind.
# CITRON_STRESS_SEEDS=1-20 runs more.
class MixedClientsTest < Minitest::Test
  FIRST, LAST = (ENV['CITRON_STRESS_SEEDS'] || '1-2').split('-').map(&:to_i)
  TERMS = %w[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms].freeze
  # What a client is told to come back for, or that its conversation outgrew
  # every slot.
  KNOWN = ['queue_full', 'unavailable', 'gpu_reset', 'server_is_overloaded', 'overloaded_error', 'context_length_exceeded', 'Prompt is too long'].freeze
  Seen = Struct.new(:id, :path, :code, :stream, :body, :wall)

  # A rig whose clients have the key, and which notes what each request got.
  class Keyed
    attr_reader :seen

    def initialize(rig)
      @rig, @seen = rig, Queue.new
    end

    def post(path, body, headers = {})
      started = clock
      @rig.post(path, body, headers.merge('x-api-key' => 'k')).tap do |reply|
        @seen << Seen.new(reply['x-request-id'], path, reply.code, body[:stream], reply.body, clock-started)
      end
    end

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
  end

  def test_all_at_once
    (FIRST..(LAST || FIRST)).each { |seed| run_clients(seed) }
  end

  def run_clients(seed)
    @lock, @tally = Mutex.new, Hash.new(0)
    ServerRig.open(gpu_index: [1, 2], parallel: [2, 4], context_size: [8000, 8000], reasoning: 'high', api_key: 'k', admin_token: 't', queue_depth: 6, quantum: 4,
                   gpu_retry: 0.05, setup: ->(engine) { engine.prefill_delay, engine.prefill_chunk, engine.token_delay = 0.001, 200, 0.0002 }) do |rig|
      threads = Thread.list
      rig.engines.each { |engine| engine.reply = ->(request) { reply_to(rig, request) } }
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      # More may come in a minute than the log takes.
      rig.app.define_singleton_method(:log_refusal?) { true }
      server = Keyed.new(rig)
      running = true
      admin, faults = %i[come_and_go fail_now_and_then].each_with_index.map do |step, i|
        rng = Random.new(seed*2+i)
        Thread.new { send(step, rig, rng) while running }
      end
      Array.new(9) { |c| Thread.new { client(c, server, Random.new(seed*100+c)) } }.each(&:join)
      running = false
      [admin, faults].each(&:join)
      [1, 2].each { |gpu| rig.post("/admin/gpus/#{gpu}/resume", '', 'Authorization' => 'Bearer t') }
      rig.wait_until { rig.get('/health').json['status'] == 'ok' && rig.app.live_requests.empty? }
      STDERR.puts "seed #{seed}: #{@tally.sort_by { |k, _| k.to_s }.to_h}" if ENV['SHOW']
      %i[claude codex chat].each { |kind| assert_operator @tally[kind], :>=, 3, "seed #{seed}: #{@tally}" }
      check_records(rig, Array.new(server.seen.size) { server.seen.pop }, "seed #{seed}")
      check_nothing_left(rig, threads, "seed #{seed}")
    end
  end

  # What a conversation asks last says what it gets: "say NAME" or "call NAME".
  def reply_to(rig, request)
    text = rig.app.send(:prompt_text, request.ids.last(60))
    verb, name = text.scan(/(say|call) (n\w+)/).last
    verb == 'call' ? rig.tokens("For #{name}.</think>#{call(text, name)}") : rig.tokens("For #{name}.</think>Said #{name}.")
  end

  def call(text, name)
    tool, field = text.include?('codex') ? %w[apply_patch input] : %w[Read file_path]
    "<tool_call>\n<function=#{tool}>\n<parameter=#{field}>\n#{name}\n</parameter>\n</function>\n</tool_call>"
  end

  def come_and_go(rig, rng)
    reply = rig.post("/admin/gpus/#{rng.rand(1..2)}/#{%w[drain resume resume].sample(random: rng)}", '', 'Authorization' => 'Bearer t')
    assert_includes [202, 409], reply.code, reply.body
    count(reply.json['state'] || :last_gpu)
    sleep 0.01+rng.rand*0.04
  end

  def fail_now_and_then(rig, rng)
    rig.engines[1].fail(Citron::GpuError.new('Vulkan returned -4'), on: rng.rand(1..6), after: rng.rand(0..12))
    sleep 0.02
  end

  def client(number, server, rng)
    # Some outgrow the small slots, some do not fit them from the start.
    filler = 'word '*[5, 5, 700, 1500, 2500].sample(random: rng)
    kind = %i[claude codex chat][number % 3]
    3.times do |n|
      talk = {claude: Claude, codex: CodexAgent, chat: Chat}.fetch(kind).new(server, "c#{number}-#{n}", rng)
      rng.rand(2..4).times do |turn|
        verb, name = %w[say call].sample(random: rng), "n#{number}x#{n}x#{turn}"
        got = talk.ask("#{filler} #{kind} #{verb} #{name}") or (count(:failed); sleep(0.03); next)
        assert_equal ["For #{name}.", *(verb == 'call' ? [nil, name] : ["Said #{name}.", nil])], got
        count(kind)
      end
    end
  end

  # Each gives [reasoning, text, what it called its tool with], or nil.
  class Claude
    def initialize(server, name, _rng) = @agent = ClaudeCode.new(server, session: name)

    def ask(text)
      kept = @agent.messages.dup
      # The answers to its last calls come with the question.
      calls = kept.last ? kept.last[:content].select { |block| block['type'] == 'tool_use' } : []
      reply = @agent.send(calls.map { |c| {type: 'tool_result', tool_use_id: c['id'], content: 'done'} }+[{type: 'text', text: text}])
      thinking, said, called = %w[thinking text tool_use].map { |type| reply['content'].find { |block| block['type'] == type } }
      [thinking['thinking'], said&.fetch('text'), called&.dig('input', 'file_path')]
    rescue RuntimeError
      @agent.messages.replace(kept)
      nil
    end
  end

  class CodexAgent
    def initialize(server, name, _rng)
      @agent = Codex.new(server)
      @agent.extra = {prompt_cache_key: name}
    end

    def ask(text)
      kept = @agent.input.dup
      calls = kept.last['type'].to_s.end_with?('_call') ? [kept.last] : []
      items = @agent.send(*calls.map { |c| {type: 'custom_tool_call_output', call_id: c['call_id'], output: 'done'} },
                          {type: 'message', role: 'user', content: [{type: 'input_text', text: text}]})
      thinking, said, called = %w[reasoning message custom_tool_call].map { |type| items.find { |item| item['type'] == type } }
      [thinking['encrypted_content'].delete_prefix('citron:'), said&.dig('content', 0, 'text'), called&.fetch('input')]
    rescue RuntimeError
      @agent.input.replace(kept)
      nil
    end
  end

  class Chat
    TOOLS = [{type: 'function', function: {name: 'Read', parameters: {type: 'object', properties: {file_path: {type: 'string'}}}}}].freeze

    def initialize(server, name, rng)
      @server, @name, @rng, @messages = server, name, rng, []
    end

    def ask(text)
      asked = [*@messages, {role: 'user', content: text}]
      stream = @rng.rand < 0.5
      reply = @server.post('/v1/chat/completions', {messages: asked, tools: TOOLS, stream: stream, prompt_cache_key: @name, max_tokens: 200})
      return unless reply.code == 200
      message = stream ? whole(reply.events) : reply.json.dig('choices', 0, 'message')
      return unless message
      call = message['tool_calls']&.first
      @messages = [*asked, {role: 'assistant', content: message['content'].to_s}]
      [message['reasoning_content'], (message['content'] unless message['content'].to_s.empty?), call && JSON.parse(call.dig('function', 'arguments'))['file_path']]
    end

    def whole(events)
      return if events.any? { |event| event.is_a?(Hash) && event['error'] }
      deltas = events.grep(Hash).filter_map { |event| event.dig('choices', 0, 'delta') }
      text = ->(field) { deltas.filter_map { |delta| delta[field] }.join }
      {'reasoning_content' => text.('reasoning_content'), 'content' => text.('content'), 'tool_calls' => deltas.filter_map { |delta| delta['tool_calls'] }.flatten}
    end
  end

  def count(what) = @lock.synchronize { @tally[what] += 1 }

  # One record for each request, which tells the same as its client's reply.
  def check_records(rig, seen, seed)
    rig.wait_until { rig.app.request_log.records(type: 'request').size == seen.size }
    records = rig.app.request_log.records(type: 'request').to_h { |record| [record['id'], record] }
    assert_equal seen.map(&:id).sort, records.keys.sort, seed
    seen.each do |reply|
      record = records.fetch(reply.id)
      told = "#{seed}: #{record}"
      cut = reply.code == 200 && reply.stream && reply.body.match?(/"type":"(error|response\.failed)"|^data: \{"error"/)
      if reply.code == 200 && !cut
        assert_equal 'ok', record['status'], told
      else
        refute_equal 'ok', record['status'], told
        # Only a failure of the engine says nothing more.
        code = reply.body[/"(#{KNOWN.join('|')})/, 1]
        assert_equal record['status'] == 'error', code.nil?, "#{told} #{reply.body[-300..]}"
      end
      assert_equal 1, record['gpu'][/\d+/].to_i, told if record['gpu'] && record['prompt_tokens'] >= 2000
      next unless record.key?('tail_ms')
      assert_in_delta record['duration_ms'], record.values_at(*TERMS).sum, 5, told
      assert_operator record['duration_ms'], :<=, reply.wall+1, told
      assert_operator record['lost_ms'], :<=, record['queue_ms']+1, told if record['requeued']
      assert_operator record['context_peak'], :<=, record['gpu'] == 'GPU 1' ? 4000 : 2000, told if record['context_peak']
    end
    count = records.values.map { |record| record['status'] }.tally
    metrics = rig.get('/metrics', 'x-api-key' => 'k').body
    count.each { |status, n| assert_equal n, metrics.scan(/^citron_requests_total\{status="#{status}",.*\} (\d+)$/).flatten.sum(&:to_i), "#{seed} #{status}" }
    # The records and the counters know the same time in slots.
    held = records.values.sum { |r| r.key?('tail_ms') ? r['duration_ms']-r['parse_ms']-r['queue_ms']+r['lost_ms'].to_f : 0 }/1000
    usage = rig.app.snapshot
    assert_in_delta held, usage[:busy_slot_seconds].sum, 0.05+held*0.03, seed
    usage[:busy_slot_seconds].zip(usage[:slot_seconds], usage[:full_seconds]) do |busy, slots, full|
      assert_operator busy, :<=, slots, seed
      assert_operator full, :<=, busy, seed
    end
  end

  def check_nothing_left(rig, threads, seed)
    scheduler, router = %i[@scheduler @router].map { |name| rig.app.instance_variable_get(name) }
    rig.wait_until { scheduler.active.zero? }
    assert_equal [0, scheduler.groups], [scheduler.queued, scheduler.instance_variable_get(:@free)], seed
    assert_empty router.instance_variable_get(:@claims), seed
    assert_equal 0, router.looping, seed
    rig.engines.each do |engine|
      stats = engine.stats
      assert_equal stats[:started], stats.values_at(:finished, :cancelled, :failed).sum, seed
    end
    rig.wait_until { (Thread.list-threads).none? { |thread| thread.alive? && thread.name == 'citron-admin' } }
    refute_match(/undefined|NoMethodError|TypeError|could not count/, rig.log, seed)
    assert_equal 401, rig.get('/props').code
  end
end
