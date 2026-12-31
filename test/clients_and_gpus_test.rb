require 'minitest/autorun'
require_relative 'support/api_clients'
require_relative 'support/server_rig'

# /v1/messages and /v1/responses on GPUs whose slots differ and that leave
# service, and what the records say of their requests.
class ClientsAndGpusTest < Minitest::Test
  TERMS = %w[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms].freeze
  CALL = "<tool_call>\n<function=Read>\n<parameter=file_path>\n/a\n</parameter>\n</function>\n</tool_call>".freeze

  # Two slots of 4000 tokens and four of 1000, unless options say otherwise.
  def open(**options)
    ServerRig.open(**{gpu_index: [1, 2], parallel: [2, 4], context_size: [8000, 4000], reasoning: 'high'}, **options) do |rig|
      rig.engines.each { |engine| engine.reply = rig.tokens('Hm, so.</think>Hello there.') }
      rig.wait_until { rig.get('/health').json['status'] == 'ok' }
      yield rig, *rig.engines
    end
  end

  def records(rig) = rig.app.request_log.records(type: 'request')

  def finished(rig, count)
    rig.wait_until { records(rig).size == count }
    records(rig)
  end

  def claude(rig, n = 5, headers: {}, **body)
    rig.post('/v1/messages', {model: 'rig', max_tokens: 100, thinking: {type: 'adaptive'}, messages: [{role: 'user', content: 'word '*n}]}.merge(body), headers)
  end

  def codex(rig, n = 5, headers: {}, **body) = rig.post('/v1/responses', {model: 'rig', input: 'word '*n, reasoning: {effort: 'high'}}.merge(body), headers)

  def adds_up(record) = assert_in_delta(record['duration_ms'], record.values_at(*TERMS).sum, 5, record)

  def test_a_reply_from_a_slot_smaller_than_the_largest
    open do |rig, _, second|
      rig.post('/admin/gpus/1/drain', '')
      rig.wait_until { rig.get('/health').json['gpus'][0]['state'] == 'drained' }
      # Neither says how long the reply may be, or both ask for more than there is.
      [{}, {max_tokens: 32_000, max_output_tokens: 32_000}].each do |limit|
        [false, true].each do |stream|
          a, b = claude(rig, max_tokens: nil, stream: stream, **limit), codex(rig, stream: stream, **limit)
          assert_equal [200, 200], [a.code, b.code], a.body+b.body
          a = stream ? ClaudeCode.new(rig).read(a.body) : a.json
          b = stream ? EventStream.read(b.body).last['response'] : b.json
          assert_equal [%w[thinking text], 'end_turn'], [a['content'].map { |block| block['type'] }, a['stop_reason']]
          assert_equal [%w[reasoning message], 'completed'], [b['output'].map { |item| item['type'] }, b['status']]
          second.requests.last(2).each { |request| assert_equal 1000, request.ids.size+request.limit }
        end
      end
      # The reply is remembered: the next prompt begins with its very tokens.
      agent = ClaudeCode.new(rig)
      agent.extra = {tools: []}
      2.times { agent.say('Hi') }
      before, after = second.requests.last(2)
      assert_equal before.ids+before.reply, after.ids.first(before.ids.size+before.reply.size)
    end
  end

  # What is only out of reach for now must not make a client cut its history.
  def test_prompts_that_no_gpu_in_service_holds
    open(gpu_retry: 0) do |rig, first|
      first.hold
      busy = Array.new(2) { Thread.new { claude(rig, 1500) } }
      rig.wait_until { first.requests.size == 2 }
      waiting = [true, false].flat_map { |stream| [Thread.new { claude(rig, 1500, stream: stream) }, Thread.new { codex(rig, 1500, stream: stream) }] }
      rig.wait_until { rig.app.snapshot[:queued] == 4 }
      assert_equal 202, rig.post('/admin/gpus/1/drain', '').code
      a, b, c, d = waiting.map(&:value)
      failed = EventStream.read(b.body).last
      assert_equal ['response.failed', 'server_is_overloaded'], [failed['type'], failed.dig('response', 'error', 'code')]
      assert_equal %w[error overloaded_error], EventStream.read(a.body).last.then { |event| [event['type'], event.dig('error', 'type')] }
      # And at once, before any wait.
      [[c, 'overloaded_error', d, 'server_is_overloaded'], [claude(rig, 1500), 'overloaded_error', codex(rig, 1500), 'server_is_overloaded']].each do |m, type, r, code|
        assert_equal [503, type, 503, code], [m.code, m.error['type'], r.code, r.error['code']]
        [m, r].each { |reply| assert_match(/\ANo GPU in service has slots for a prompt of \d+ tokens\z/, reply.error['message']) }
      end
      assert_equal [400, 400], [claude(rig, 4100), codex(rig, 4100)].map(&:code)
      assert_equal [200, 200], [claude(rig), codex(rig)].map(&:code)
      first.release
      assert_equal [200, 200], busy.map { |client| client.value.code }
      list = finished(rig, 12)
      assert_equal({'unavailable' => 6, 'context_length_exceeded' => 2, nil => 4}, list.map { |record| record['refusal'] }.tally)
      # The ones that waited have their times.
      waited = list.select { |record| record['refusal'] == 'unavailable' && record['duration_ms'] }
      assert_equal 4, waited.size
      waited.each { |record| adds_up(record) }
    end
  end

  def test_the_records_of_their_requests
    open(guided_output: false) do |rig, *engines|
      engines.each { |engine| engine.prefill_delay = engine.token_delay = 0.002 }
      labelled = {'X-Citron-Label' => 'run-17'}
      claude(rig, headers: labelled, metadata: {user_id: '{"device_id":"d","account_uuid":"u","session_id":"s"}'})
      codex(rig, headers: labelled, user: 'someone')
      claude(rig, stream: true, metadata: {user_id: 'someone'})
      codex(rig, stream: true, user: 'someone')
      codex(rig, citron: {label: 'review'})
      list = finished(rig, 5)
      assert_equal ['run-17', 'run-17', nil, 'someone', 'review'], list.map { |record| record['label'] }
      list.each do |record|
        adds_up(record)
        assert_equal [2, 'ok'], record.values_at('v', 'status')
        # After the reasoning.
        assert_operator record['ttfc_ms'], :>, record['ttft_ms']
        assert_operator record['prefill_own_ms'], :>, 0
      end

      refused = [claude(rig, headers: labelled, output_config: {format: {type: 'json_schema'}}), claude(rig, headers: labelled, messages: []),
                 claude(rig, headers: labelled, model: 'other'), codex(rig, headers: labelled, previous_response_id: 'x'), codex(rig, headers: labelled, input: []),
                 codex(rig, headers: labelled, text: {format: {type: 'json_schema'}}), claude(rig, 4100, headers: {**labelled, 'x-claude-code-session-id' => 's'})]
      assert_equal %w[unsupported_parameter invalid_request model_not_found unsupported_parameter invalid_request unsupported_parameter context_length_exceeded],
                   (list = finished(rig, 12).last(7)).map { |record| record['refusal'] }
      assert_equal refused.map { |reply| reply['x-request-id'] }, list.map { |record| record['id'] }
      list.each { |record| assert_equal ['refused', 'run-17', 2, true], [*record.values_at('status', 'label', 'v'), record.key?('parse_ms')] }
      assert_operator list.last['prompt_tokens'], :>, 4100
      assert list.last['key']
      metrics = rig.get('/metrics').body
      assert_includes metrics, %(citron_requests_total{status="ok",finish_reason="stop"} 5\n)
      assert_includes metrics, %(citron_requests_total{status="refused",finish_reason="none"} 7\n)
      refute_match(/run-17|someone|session_id/, metrics)
    end
  end
end
