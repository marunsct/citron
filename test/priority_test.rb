require 'minitest/autorun'
require_relative 'support/server_rig'

# --queue-age-limit, --reserve-slots and what makes a request urgent, through
# the whole server.
class PriorityTest < Minitest::Test
  MESSAGES = [{role: 'user', content: 'Hi'}].freeze

  # Requests by key in the order in which they ran, behind one that holds the
  # only slot. each: [key, headers, body, path].
  def ran(rig, each)
    rig.engine.hold
    threads = [Thread.new { rig.chat(prompt_cache_key: 'first') }]
    rig.wait_until { rig.engine.requests.size == 1 }
    each.each_with_index do |(key, headers, body, path), i|
      threads << Thread.new { rig.post(path || '/v1/chat/completions', {messages: MESSAGES, max_tokens: 5, prompt_cache_key: key}.merge(body || {}), headers || {}) }
      rig.wait_until { rig.app.snapshot[:queued] == i+1 }
    end
    yield if block_given?
    rig.engine.release
    assert_equal [200], threads.map { |t| t.value.code }.uniq
    rig.engine.requests.map(&:key).drop(1)
  end

  def record(rig, key)
    name = Digest::SHA256.hexdigest(key)[0, 8]
    rig.wait_until { rig.get('/stats/requests').json.find { |r| r['key'] == name } }
  end

  def test_who_says_how_urgent_a_request_is
    ServerRig.open(client_priority_hints: true) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      order = ran(rig, [['normal'], ['low', {'X-Citron-Priority' => 'low'}], ['body', {'X-Citron-Priority' => 'low'}, {citron: {priority: 'high'}}],
                        ['flex', {}, {service_tier: 'flex'}], ['tier', {}, {service_tier: 'priority'}], ['auto', {}, {service_tier: 'auto'}]]) do
        waiting = rig.get('/stats').json['live'].to_h { |r| [r['priority'], true] }
        assert_equal [nil, 'high', 'low'], waiting.keys.sort_by(&:to_s)
      end
      assert_equal %w[body tier normal auto low flex], order
      assert_equal [nil, 'low', 'high', nil], %w[normal low body auto].map { |key| record(rig, key)['priority'] }
      assert_includes rig.get('/props').json['citron']['features'], 'priority'
    end
  end

  def test_a_priority_that_is_none_is_refused
    ServerRig.open do |rig|
      [[{citron: {priority: 'urgent'}}, {}, 'citron.priority'], [{citron: {priority: 1}}, {}, 'citron.priority'],
       [{}, {'X-Citron-Priority' => '5'}, 'X-Citron-Priority']].each do |body, headers, param|
        response = rig.chat(headers: headers, **body)
        assert_equal [400, 'invalid_request', param], [response.code, *response.error.values_at('code', 'param')]
        assert_match(/must be high, normal or low/, response.error['message'])
      end
    end
  end

  # What the headers of the two clients say loses to what is meant for us.
  def test_the_hints_of_clients
    ServerRig.open(client_priority_hints: true) do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      sub, main = %w[subagent main].map { |kind| {'x-claude-code-request-class' => kind} }
      codex = {'x-openai-subagent' => 'review'}
      messages, responses = '/v1/messages', '/v1/responses'
      order = ran(rig, [['sub', sub, {}, messages], ['main', main, {}, messages], ['asked', sub.merge('x-citron-priority' => 'high'), {}, messages],
                        ['codex', codex, {input: 'Hi'}, responses], ['fast', codex, {input: 'Hi', service_tier: 'priority'}, responses],
                        ['plain', {}, {input: 'Hi'}, responses]])
      assert_equal %w[asked fast main plain sub codex], order
    end
  end

  # What clients say to any server, unasked, moves nobody unless we are told
  # to listen; what is meant for us always does.
  def test_the_hints_of_clients_count_only_if_wanted
    ServerRig.open(queue_depth: 20) do |rig|
      rig.engine.reply = rig.tokens('</think>Hello.')
      messages, responses = '/v1/messages', '/v1/responses'
      each = %w[subagent compaction auxiliary workflow main].map { |kind| [kind, {'x-claude-code-request-class' => kind}, {}, messages] } +
             [['codex', {'x-openai-subagent' => 'review'}, {input: 'Hi'}, responses], ['flex', {}, {service_tier: 'flex'}],
              ['tier', {'x-openai-subagent' => 'review'}, {input: 'Hi', service_tier: 'priority'}, responses], ['plain']]
      assert_equal each.map(&:first), ran(rig, each)
      each.each { |key,| refute record(rig, key).key?('priority'), key }
      asked = [['low', {'x-citron-priority' => 'low'}, {input: 'Hi'}, responses], ['none'], ['high', {'x-claude-code-request-class' => 'subagent'}, {citron: {priority: 'high'}}, messages]]
      rig.engine.requests.clear
      assert_equal %w[high none low], ran(rig, asked)
    end
  end

  # A server that nobody tells anything runs requests as they come; one whose
  # line is empty runs any at once.
  def test_without_priorities_or_a_line_nothing_changes
    ServerRig.open(queue_depth: 20) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      keys = Array.new(12, &:to_s)
      assert_equal keys, ran(rig, keys.map { |key| [key] })
      refute record(rig, '3').key?('priority')
      %w[low high].each { |priority| assert_equal 200, rig.chat(citron: {priority: priority}).code }
    end
  end

  # The reserved slot takes an urgent request at once while others wait.
  def test_a_reserved_slot
    ServerRig.open(parallel: 3, reserve_slots: 1) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      rig.engine.hold
      agents = Array.new(4) { |i| Thread.new { rig.chat(prompt_cache_key: "agent#{i}") } }
      rig.wait_until { rig.app.snapshot.values_at(:busy, :queued) == [2, 2] }
      chat = Thread.new { rig.chat(prompt_cache_key: 'chat', citron: {priority: 'high'}) }
      rig.wait_until { rig.engine.requests.any? { |r| r.key == 'chat' } }
      assert_equal [3, 2], rig.app.snapshot.values_at(:busy, :queued)
      rig.engine.release
      assert_equal [200]*5, [*agents, chat].map { |t| t.value.code }
    end
    assert_raises(ArgumentError) { ServerRig.open(parallel: 2, reserve_slots: 2) }
  end
end
