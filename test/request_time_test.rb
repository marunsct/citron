require 'minitest/autorun'
require 'tmpdir'
require_relative 'support/server_rig'

# The time fields of a request's record, its reply's timings, the saturation
# counters and the histograms, through the whole server.
class RequestTimeTest < Minitest::Test
  TERMS = %w[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms].freeze
  BLOCKED = %w[blocked_setup_ms blocked_prefill_ms blocked_decode_ms].freeze

  # What a prompt cache does before it can read the prompt.
  class SlowSetup < FakeEngine
    attr_accessor :setup

    def generate(ids, limit, **options)
      sleep(@setup&.call(options[:key]) || 0)
      super
    end
  end

  def records(rig) = rig.app.request_log.records(type: 'request')

  # A client's reply comes a moment after its record, or before it.
  def finished(rig, count)
    rig.wait_until { records(rig).size == count }
    records(rig)
  end

  def assert_adds_up(record)
    assert_in_delta record['duration_ms'], record.values_at(*TERMS).sum, 5, record
    return unless record['prefill_own_ms']
    waited = record['prefill_ms'] - record['prefill_own_ms'] + record['decode_ms'] - record['decode_own_ms']
    # The rest of the wait is the server's own work between turns.
    assert_operator record.values_at(*BLOCKED).sum, :<=, waited+3, record
  end

  # B arrives while the GPU thread is on A's prompt, then restores its
  # conversation: all of that used to be in no field.
  def test_the_wait_behind_another_prompt_and_the_restore_show
    ServerRig.open(engine: SlowSetup.method(:new), parallel: 2) do |rig|
      engine = rig.engine
      engine.reply = rig.tokens('Hello there.')
      engine.setup = ->(key) { key == 'a' ? 0.5 : 0.3 }
      a = Thread.new { rig.chat(prompt_cache_key: 'a') }
      rig.wait_until { rig.app.live_requests.any? { |live| live[:phase] == 'restoring' } }
      b = Thread.new { rig.chat(prompt_cache_key: 'b') }
      rig.wait_until { rig.app.live_requests.size == 2 }
      sleep 0.05
      # It has a slot: not queued any more.
      waiting = rig.app.live_requests.last
      assert_equal 'waiting_gpu', waiting[:phase]
      assert_operator waiting[:phase_ms], :>=, 40
      assert_operator waiting[:age_ms], :>=, waiting[:phase_ms]
      assert_equal 0, rig.app.snapshot[:queued]
      reply = b.value
      a.join
      first, second = finished(rig, 2)
      [first, second].each { |record| assert_adds_up(record) }
      assert_in_delta 500, first['setup_ms'], 150
      assert_in_delta 300, second['setup_ms'], 150
      hidden = second['gpu_wait_ms'] + second['setup_ms']
      assert_in_delta second['duration_ms'], hidden, 150
      assert_operator second['ttft_ms'], :>=, hidden
      # The client gets the same numbers.
      timings = reply.json['timings']
      %w[gpu_wait_ms setup_ms prefill_own_ms tail_ms ttft_ms ttfc_ms blocked_decode_ms context_peak slot].each do |field|
        assert_equal second.fetch(field), timings.fetch(field), field
      end
    end
  end

  # Plain, streamed, with a tool call, cut off by the limit, given up by the
  # client, turned away, and some that lose their GPU.
  def test_the_time_of_a_hundred_mixed_requests_adds_up
    setup = lambda do |engine|
      engine.prefill_delay, engine.prefill_chunk, engine.token_delay = 0.002, 10, 0.0005
      engine.setup = ->(_) { 0.002 }
    end
    ServerRig.open(engine: SlowSetup.method(:new), setup: setup, gpu_index: [1, 2], parallel: 2, quantum: 4, queue_depth: 6) do |rig|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      replies = [rig.tokens('One two three four five six.'), rig.tokens("<tool_call>\n<function=f>\n</function>\n</tool_call>"), rig.tokens('more '*60)]
      tools = [{type: 'function', function: {name: 'f', parameters: {type: 'object', properties: {}}}}]
      rig.engines.each { |engine| engine.reply = ->(request) { replies[{1 => 1, 4 => 2, 6 => 1}.fetch(request.key.to_i % 10, 0)] } }
      # Several, as one may hit a stream that has begun or a client that left.
      rig.engines.each { |engine| [9, 19, 29].each { |n| engine.fail(Citron::GpuError.new('Vulkan returned -4'), on: n, after: 2) } }
      numbers, walls = Queue.new.tap { |queue| 100.times { |i| queue << i }; queue.close }, {}
      Array.new(11) do
        Thread.new do
          while (i = numbers.pop)
            body = {prompt_cache_key: i.to_s, stream: i % 5 == 2}
            body[:tools] = tools if i % 5 == 1
            body[:max_tokens] = 4 if i % 5 == 3
            if i % 10 == 4
              rig.socket('/v1/chat/completions', {**body, messages: [{role: 'user', content: 'Hi'}], stream: true}).then do |socket|
                # It has a place in line before the first event.
                nil until socket.gets.start_with?('data: ') if socket.gets.include?('200')
                socket.close
              end
              next
            end
            started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
            reply = rig.chat('word '*(i+1), **body)
            walls[reply['x-request-id']] = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - started
            # Else the clients that are turned away use up the numbers.
            sleep 0.05 if reply.code == 503
          end
        end
      end.each(&:join)
      list = finished(rig, 100)
      ran = list.reject { |record| record['status'] == 'refused' && !record.key?('tail_ms') }
      ran.each { |record| assert_adds_up(record) }
      %w[ok refused cancelled].each { |status| assert_includes list.map { |r| r['status'] }, status }
      assert_equal %w[length stop tool_calls], list.filter_map { |r| r['finish_reason'] }.uniq.sort
      assert_equal [2], list.map { |r| r['v'] }.uniq
      requeued = list.select { |record| record['requeued'] }
      refute_empty requeued
      requeued.each do |record|
        assert_operator record['lost_ms'], :>, 0
        assert_operator record['lost_ms'], :<=, record['queue_ms']+1
        assert_operator record['lost_own_ms'], :<=, record['lost_ms']+0.1
      end
      # No record claims more time than its client saw go by.
      ran.each { |record| assert_operator record['duration_ms'], :<=, walls[record['id']]+1 if walls[record['id']] }
      check_metrics(rig, list)
    end
  end

  LINE = /\A(citron_[a-z0-9_]+)(\{(?:[a-z_]+="(?:[^"\\]|\\.)*",?)*\})? (-?[0-9.e+-]+|NaN)\z/

  # /metrics as a scraper reads it, and against the records.
  def check_metrics(rig, list)
    types, helps, samples = {}, {}, {}
    rig.get('/metrics').body.each_line(chomp: true) do |line|
      if line.start_with?('# ')
        _, kind, name, rest = line.split(' ', 4)
        table = kind == 'TYPE' ? types : helps
        refute table.key?(name), line
        table[name] = rest
        next
      end
      name, labels, value = line.match(LINE)&.captures
      assert name, line
      assert types[name] || types[name.sub(/_(bucket|sum|count)\z/, '')] == 'histogram', line
      refute samples.key?([name, labels]), line
      samples[[name, labels]] = value.to_f
    end
    assert_equal types.keys, helps.keys
    ok = list.select { |record| record['status'] == 'ok' }
    total = ->(name) { samples.sum { |(n, _), value| n == "citron_#{name}" ? value : 0 } }
    assert_equal 100, total.('requests_total')
    assert_equal list.count { |r| r['status'] == 'refused' }, samples[['citron_requests_total', '{status="refused",finish_reason="none"}']]
    Citron::Metrics::HISTOGRAMS.each_key { |name| assert_operator total.("#{name}_count"), :<=, ok.size, name }
    assert_equal ok.size, total.('request_duration_seconds_count')
    assert_equal ok.sum { |r| r['generated_tokens'] }, total.('request_generated_tokens_sum')
    assert_in_delta ok.sum { |r| r['duration_ms'] }/1000.0, total.('request_duration_seconds_sum'), 0.1
    buckets = samples.filter_map { |(name, labels), value| [labels[/le="([^"]+)"/, 1], value] if name == 'citron_request_duration_seconds_bucket' }
    assert_equal ['+Inf', ok.size.to_f], buckets.last
    assert_equal buckets.map(&:last).sort, buckets.map(&:last)
    # Every request that had a place in line, whatever became of it.
    time = list.sum { |record| record.key?('tail_ms') ? record['duration_ms'] : 0 }/1000.0
    assert_in_delta time, total.('request_phase_seconds_total'), 0.15
    assert_operator total.('slot_busy_seconds_total'), :>, 0
    assert_operator total.('queue_wait_seconds_total'), :>, 0
    assert_equal 6, total.('queue_peak')
    assert_equal 1, total.('build_info')
    assert_includes rig.get('/metrics').body, 'citron_config_info{slots="4",context="4096",gpus="1,2",shapes="2x4096,2x4096",preset=""} 1'
  end

  def test_the_first_token_of_the_answer_is_told_from_the_first_of_all
    ServerRig.open(reasoning: 'high') do |rig|
      rig.engine.token_delay = 0.02
      rig.engine.reply = rig.tokens('One two three four five.</think>Hi.')
      rig.chat
      rig.engine.reply = rig.tokens('One two three four five.')
      rig.chat
      answered, unanswered = finished(rig, 2)
      assert_operator answered['ttfc_ms'] - answered['ttft_ms'], :>=, 100
      refute unanswered.key?('ttfc_ms')
      assert_operator unanswered['ttft_ms'], :>, 0
    end
  end

  # A request that ends before its prompt was read keeps what is known of it.
  def test_a_cancelled_prompt_keeps_its_times
    ServerRig.open do |rig|
      rig.engine.cached = 5
      rig.engine.hold
      client = rig.socket('/v1/chat/completions', {messages: [{role: 'user', content: 'Hi'}]})
      rig.wait_until { rig.engine.requests.size == 1 }
      sleep 0.05
      client.close
      record, = finished(rig, 1)
      assert_equal 'cancelled', record['status']
      assert_adds_up(record)
      assert_operator record['prefill_ms'], :>=, 45
      assert_equal [27, 5, 22, 0], record.values_at('prompt_tokens', 'cached_tokens', 'prefill_tokens', 'generated_tokens')
    end
  end

  def test_labels_name_a_request_in_the_log_and_nowhere_else
    ServerRig.open do |rig|
      rig.chat(user: 'harness', citron: {label: 'review'}, headers: {'X-Citron-Label' => 'run-17'})
      rig.chat(user: 'harness', citron: {label: "re\nview "+'x'*100})
      rig.chat(user: 'harness')
      rig.chat(user: {id: 1})
      refused = rig.chat(user: 'harness', n: 2)
      assert_equal 400, refused.code
      bad = rig.chat(citron: {label: 5})
      assert_equal [400, 'citron.label'], [bad.code, bad.error['param']]
      assert_equal ['run-17', 'review '+'x'*57, 'harness', nil, 'harness', nil], finished(rig, 6).map { |r| r['label'] }
      refute_match(/run-17|harness/, rig.get('/metrics').body)
    end
  end

  def test_the_minute_snapshot_holds_counters_that_only_grow
    ServerRig.open(parallel: 2, gpu_index: [1, 2]) do |rig|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      rig.chat(n: 2)
      rig.engine.reply = rig.tokens('Hello.')
      rig.chat
      before = rig.app.snapshot(minute: true)
      assert_equal({'unsupported_parameter' => 1}, before[:refusals])
      assert_equal [2]*5, before.values_at(:slot_seconds, :busy_slot_seconds, :full_seconds, :gpu_phase_seconds, :rows).map(&:size)
      assert_equal %i[busy prefill cache decode_batched decode_alone other], before[:gpu_phase_seconds].first.keys
      after = rig.app.snapshot
      after[:gpu_phase_seconds].zip(before[:gpu_phase_seconds]) { |now, was| now.each { |phase, s| assert_operator s, :>=, was[phase] } }
      assert_operator JSON.generate(after).bytesize, :<, 4096
    end
  end

  # A drained GPU's slots count neither as idle nor as full.
  def test_the_counters_of_gpus_with_different_slots
    ServerRig.open(gpu_index: [1, 2], parallel: [1, 3], context_size: [4000, 3000]) do |rig|
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      rig.engines.each { |engine| engine.reply = rig.tokens('Hello.') }
      assert_includes rig.get('/metrics').body, 'citron_config_info{slots="4",context="4000",gpus="1,2",shapes="1x4000,3x1000",preset=""} 1'
      rig.engines.each(&:hold)
      # Only the first GPU holds it, which is full then.
      long = Thread.new { rig.chat('word '*1500, max_tokens: 5) }
      rig.wait_until { rig.engine.requests.size == 1 }
      waiting = Thread.new { rig.chat('word '*1600, max_tokens: 5) }
      rig.wait_until { rig.app.snapshot[:queued] == 1 }
      before = rig.app.snapshot
      sleep 0.1
      after = rig.app.snapshot
      grown = ->(field) { [*after[field]].zip([*before[field]]).map { |now, was| now-was } }
      time = grown.(:busy_slot_seconds).first
      assert_operator time, :>=, 0.1
      assert_in_delta time, grown.(:full_seconds).first, 0.002
      assert_in_delta time, grown.(:queue_seconds).first, 0.002
      # Not out of room: the slots of the other GPU are free, if too small.
      assert_equal [0, 0, 0], [*grown.(:all_full_seconds), grown.(:full_seconds)[1], grown.(:busy_slot_seconds)[1]]
      grown.(:slot_seconds).zip([1, 3]) { |seconds, slots| assert_in_delta slots*time, seconds, 0.006 }
      rig.engines.each(&:release)
      assert_equal [200, 200], [long, waiting].map { |client| client.value.code }
      finished(rig, 2).each { |record| assert_adds_up(record) }

      rig.post('/admin/gpus/2/drain', '')
      rig.wait_until { rig.get('/health').json['gpus'][1]['state'] == 'drained' }
      idle = rig.app.snapshot
      sleep 0.05
      assert_equal idle[:slot_seconds][1], rig.app.snapshot[:slot_seconds][1]
      assert_operator rig.app.snapshot[:slot_seconds][0], :>, idle[:slot_seconds][0]
    end
  end

  # docs/observability.md has every metric, and every field of a record, a
  # snapshot and a running request.
  def test_every_field_and_metric_is_documented
    doc = File.read(File.expand_path('../docs/observability.md', __dir__))
    named = doc.scan(/`([a-z_]+)`/).flatten
    ServerRig.open(reasoning: 'high') do |rig|
      rig.engine.reply = rig.tokens('One.</think>Two.')
      rig.chat(prompt_cache_key: 'k', user: 'me')
      # As with --loop-on-request.
      rig.app.instance_variable_set(:@loop_context, 1000)
      metrics = rig.get('/metrics').body.scan(/^# TYPE (\S+)/).flatten
      assert_empty metrics - named
      record = finished(rig, 1).last
      sometimes = Citron::Server::Completion::TIMING_FIELDS.map(&:to_s) + %w[lost_own_ms requeued refusal http label client_id gpu slot]
      assert_empty record.keys + sometimes - %w[t type] - named
      live = Citron::Timings.new.live.keys.map(&:to_s)
      assert_empty live - named
      assert_empty rig.app.snapshot.keys.map(&:to_s).reject { |name| name.start_with?('store_') || name.end_with?('_bytes') } - named
    end
  end

  # Turning every token's timings into a hash is only worth it where the
  # client reads them.
  def test_timings_are_not_made_for_each_token_unasked
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens('One two three four five six seven eight.')
      made = 0
      original = Citron::Timings.instance_method(:to_h)
      Citron::Timings.define_method(:to_h) { made += 1; original.bind_call(self) }
      rig.chat(stream: true)
      assert_equal 1, made
      events = rig.chat(stream: true, timings_per_token: true).events
      assert_operator made, :>, 8
      assert_operator events.count { |event| event.is_a?(Hash) && event['timings'] }, :>, 8
    ensure
      Citron::Timings.define_method(:to_h, original)
    end
  end

  # Records of an earlier version have none of the new fields.
  def test_old_records_still_load
    Dir.mktmpdir do |dir|
      now = Time.now
      old = {t: now.to_f - 60, type: 'request', id: 'old', status: 'ok', finish_reason: 'stop', duration_ms: 900, queue_ms: 5, prompt_tokens: 100,
             cached_tokens: 40, prefill_tokens: 60, prefill_ms: 300, generated_tokens: 20, decode_ms: 500, decode_per_second: 38.0}
      File.write(File.join(dir, "requests-#{now.utc.strftime('%Y%m%d-%H')}.jsonl"),
                 "#{JSON.generate(old)}\n#{JSON.generate(t: now.to_f - 30, type: 'snapshot', busy: 1, queued: 0)}\n")
      ServerRig.open(request_log: dir) do |rig|
        rig.engine.reply = rig.tokens('Hello.')
        rig.chat
        assert_equal [nil, 2], finished(rig, 2).map { |r| r['v'] }
        stats = rig.get('/stats').json
        assert_equal 2, stats.dig('summary', 'ok')
        assert_equal %w[old], stats['recent'].map { |r| r['id'] }.last(1)
      end
    end
  end
end
