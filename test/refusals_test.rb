require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require_relative 'support/server_rig'

# Requests that are answered with an error instead of running: counted, and
# recorded like the others.
class RefusalsTest < Minitest::Test
  def records(rig, status = nil)
    rig.app.request_log.records(type: 'request').then { |list| status ? list.select { |r| r['status'] == status } : list }
  end

  def count(rig, reason) = rig.get('/metrics').body[/^citron_refusals_total\{reason="#{reason}"\} (\d+)$/, 1]&.to_i

  # Also under a key whose last effort is there to compare with.
  def test_an_effort_that_does_not_exist
    ServerRig.open(reasoning: 'high') do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      2.times do
        [{}, {reasoning_budget_tokens: 10}].each do |budget|
          response = rig.chat(prompt_cache_key: 'k', reasoning_effort: 'huge', **budget)
          assert_equal [400, 'invalid_request', 'unknown reasoning effort'], [response.code, *response.error.values_at('code', 'message')]
        end
        assert_equal 200, rig.chat(prompt_cache_key: 'k').code
      end
    end
  end

  def test_every_refusal_is_counted_and_recorded
    ServerRig.open(queue_depth: 0, context_size: 100) do |rig|
      app = rig.app
      rig.engine.reply = rig.tokens('Hello.')
      rig.engine.hold
      running = Thread.new { rig.chat }
      rig.wait_until { rig.engine.requests.size == 1 }
      model = {messages: [{role: 'user', content: 'Hi'}]}
      # Reason => status and what is sent.
      refused = {
        'queue_full' => [503, rig.chat('Hi', prompt_cache_key: 'k', stream: true)],
        'context_length_exceeded' => [400, rig.chat('Hi ' * 200)],
        'loop_unsupported' => [400, rig.chat(loop_passes: 3)],
        'unsupported_parameter' => [400, rig.chat(response_format: {type: 'json_object'})],
        'model_not_found' => [404, rig.chat(model: 'gpt')],
        'request_too_large' => [413, rig.app.stub(:request_body, ->(_) { raise Citron::Server::TooLarge }) { rig.chat }]
      }
      refused.each { |reason, (status, response)| assert_equal [status, reason], [response.code, response.error['code']] }
      invalid = [rig.post('/v1/chat/completions', '{'), rig.post('/v1/completions', '[]'), rig.chat(temperature: 'hot'),
                 rig.post('/v1/chat/completions', model, 'Content-Type' => 'text/plain')]
      assert_equal [[400, 'invalid_request']]*3 + [[415, 'invalid_request']], invalid.map { |r| [r.code, r.error['code']] }
      # What is no completion request is not counted.
      rig.get('/v1/chat/completions')
      rig.get('/v1/nothing')
      rig.engine.release
      assert_equal 200, running.value.code

      refused.each_key { |reason| assert_equal 1, count(rig, reason), reason }
      assert_equal [4, 0, 0], [count(rig, 'invalid_request'), count(rig, 'loop_busy'), count(rig, 'unavailable')]
      logged = records(rig, 'refused')
      assert_equal refused.keys + ['invalid_request']*4, logged.map { |r| r['refusal'] }
      assert_equal refused.values.map(&:first) + [400, 400, 400, 415], logged.map { |r| r['http'] }
      assert_equal 10, logged.map { |r| r['id'] }.uniq.size
      assert_equal refused.values.map { |_, response| response['x-request-id'] }, logged.first(6).map { |r| r['id'] }
      full, long = logged
      assert_equal [Digest::SHA256.hexdigest('k')[0, 8], true, rig.engine.requests[0].ids.size], full.values_at('key', 'stream', 'prompt_tokens')
      assert_kind_of Integer, full['parse_ms']
      assert_equal refused['context_length_exceeded'][1].error['prompt_tokens'], long['prompt_tokens']
      assert_equal 11, records(rig).size
      assert_empty app.live_requests

      # Not in the speeds or the chart of finished requests.
      stats = rig.get('/stats').json
      assert_equal({'ok' => 1, 'refused' => 10}, stats.dig('summary', 'statuses'))
      assert_equal [1, 1], [stats.dig('summary', 'queue_ms', 'n'), stats.dig('series', 'requests').sum]
    end
  end

  def test_a_busy_looped_place_and_no_gpu
    ServerRig.open(parallel: 2, gpu_retry: 0) do |rig|
      rig.app.instance_variable_set(:@looped, true)
      rig.app.instance_variable_set(:@loop_context, 100)
      rig.engine.hold
      running = Thread.new { rig.chat(loop_passes: 3) }
      rig.wait_until { rig.engine.requests.size == 1 }
      assert_equal [503, 'loop_busy', '1'], rig.chat(loop_passes: 3).then { |r| [r.code, r.error['code'], r['retry-after']] }
      rig.engine.release
      running.join
      rig.engine.fail_prepare = Citron::GpuError.new('Vulkan returned -4')
      3.times { rig.chat }
      # Not loop_busy: no GPU loops anything.
      assert_equal ['unavailable']*2, [rig.chat, rig.chat(loop_passes: 3)].map { |r| r.error['code'] }
      assert_nil rig.chat['retry-after']
      assert_equal [1, 3], [count(rig, 'loop_busy'), count(rig, 'unavailable')]
    end
  end

  # A request that waited in line is recorded once, by whoever sends it away.
  def test_a_request_that_waited_is_recorded_once
    ServerRig.open(gpu_retry: 0, queue_depth: 4, shutdown_grace: 5) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      rig.engine.hold
      running = Thread.new { rig.chat }
      rig.wait_until { rig.engine.requests.size == 1 }
      waiting = [false, true].map { |stream| Thread.new { rig.chat(stream: stream) } }
      rig.wait_until { rig.get('/props').json.dig('queue', 'queued') == 2 }
      rig.app.instance_variable_get(:@scheduler).disable(0)
      whole, stream = waiting.map(&:value)
      assert_equal [503, 'unavailable'], [whole.code, whole.error['code']]
      assert_equal ['unavailable', '[DONE]'], stream.events.last(2).then { |e, done| [e.dig('error', 'code'), done] }
      rig.app.instance_variable_get(:@scheduler).enable(0)
      waiting = Thread.new { rig.chat }
      rig.wait_until { rig.get('/props').json.dig('queue', 'queued') == 1 }
      rig.stop
      assert_equal [503, 'shutting_down'], waiting.value.then { |r| [r.code, r.error['code']] }
      assert_equal [503, 'shutting_down'], rig.chat.then { |r| [r.code, r.error['code']] }
      assert_equal [2, 2], [count(rig, 'unavailable'), count(rig, 'shutting_down')]
      rig.engine.release
      running.join
      rig.wait_until { rig.app.request_log.size == 5 }
      assert_equal [%w[ok], %w[refused unavailable], %w[refused unavailable], %w[shutdown shutting_down], %w[refused shutting_down]].sort,
                   records(rig).map { |r| r.values_at('status', 'refusal').compact }.sort
    end
  end

  # A client that comes back every second must not fill the day's log.
  def test_a_flood_of_refusals_is_counted_but_not_all_recorded
    ServerRig.open do |rig|
      now = 0.0
      rig.app.define_singleton_method(:monotonic) { now }
      call = rig.app.send(:open_call, {}, 'chatcmpl')
      200.times { rig.app.send(:refuse, call, 503, 'queue_full') }
      assert_equal [60, 200], [records(rig).size, count(rig, 'queue_full')]
      now = 61.0
      rig.app.send(:refuse, call, 503, 'queue_full')
      assert_equal 61, records(rig).size
    end
  end

  def test_requests_are_named_in_replies_and_logs
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      whole = rig.chat(headers: {'X-Request-Id' => 'stage 3/7'})
      assert_equal whole.json['id'], whole['x-request-id']
      stream = rig.post('/v1/completions', {prompt: 'Hi', stream: true}, 'X-Request-Id' => 'x' * 129)
      assert_equal stream.events.first['id'], stream['x-request-id']
      assert_match(/\Acmpl-/, stream['x-request-id'])
      assert_equal [[whole['x-request-id'], 'stage 3/7'], [stream['x-request-id'], nil]], records(rig).map { |r| r.values_at('id', 'client_id') }
      call = rig.app.send(:open_call, {'x-request-id' => "a\nb"}, 'chatcmpl')
      assert_nil call.client_id
      assert_nil rig.get('/props')['x-request-id']
    end
  end

  def test_retry_after_can_be_set_or_estimated
    {nil => '1', 7 => '7', auto: nil}.each do |setting, expected|
      ServerRig.open(queue_depth: 0, retry_after: setting) do |rig|
        rig.engine.token_delay = 0
        rig.engine.hold
        running = Thread.new { rig.chat }
        rig.wait_until { rig.engine.requests.size == 1 }
        assert_equal expected || '1', rig.chat['retry-after'], setting.inspect
        next if expected
        scheduler = rig.app.instance_variable_get(:@scheduler)
        # A line of one, and slots held for 12 s; then for longer than makes sense.
        scheduler.instance_variable_set(:@hold_ms, 12_000)
        scheduler.stub(:estimate, ->(ahead) { ahead.nil? ? 11.2 : flunk }) { assert_equal '12', rig.chat['retry-after'] }
        scheduler.stub(:estimate, 900) { assert_equal '30', rig.chat['retry-after'] }
      ensure
        rig&.engine&.release
        running&.join
      end
    end
  end

  def test_stats_do_not_tell_where_the_log_is
    Dir.mktmpdir do |dir|
      ServerRig.open(request_log: File.join(dir, 'requests')) do |rig|
        body = rig.get('/stats').body
        assert_equal 'requests', JSON.parse(body)['log_dir']
        refute_includes body, dir
      end
    end
  end
end
