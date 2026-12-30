require 'minitest/autorun'
require_relative 'support/server_rig'

# Looped requests that wait in line, over HTTP.
class LoopQueueTest < Minitest::Test
  def open(**options)
    ServerRig.open(gpu_index: [1, 2], parallel: 2, context_size: 8000, **options) do |rig|
      rig.engines.each { |engine| engine.reply = rig.tokens('Hello.') }
      rig.wait_until { states(rig).none?('loading') }
      yield rig, *rig.engines
    end
  end

  def states(rig) = rig.get('/props').json['replicas'].map { |r| r['state'] }
  def ask(rig, n, **body) = Thread.new { rig.chat('word '*n, **body) }

  def looping(rig)
    rig.app.instance_variable_set(:@looped, true)
    rig.app.instance_variable_set(:@loop_context, 1000)
  end

  def test_looped_requests_wait_in_line
    open(loop_queue: 1, loop_quantum: 4) do |rig, *engines|
      looping(rig)
      engines.each(&:hold)
      quanta = Queue.new
      engines.each { |engine| engine.define_singleton_method(:generate) { |*a, quantum:, loops: 1, **o, &b| quanta << [loops, quantum]; super(*a, quantum: quantum, loops: loops, **o, &b) } }
      clients = Array.new(3) { ask(rig, 5, loop_passes: 3, max_tokens: 5) }
      rig.wait_until { rig.get('/props').json['loop'].values_at('busy', 'queued') == [2, 1] && engines.map { |e| e.requests.size } == [1, 1] }
      refused = rig.chat('Hi', loop_passes: 3)
      assert_equal [503, 'loop_busy'], [refused.code, refused.error['code']]
      assert_includes rig.get('/metrics').body, "citron_loop_queued_requests 1\n"
      plain = ask(rig, 5, max_tokens: 5)
      rig.wait_until { engines.sum { |e| e.requests.size } == 3 }
      engines.each(&:release)
      assert_equal [3, 3, 3, 1], [*clients, plain].map { |t| t.value.json.dig('timings', 'loop_passes') }
      assert_equal({[3, 4] => 3, [1, 32] => 1}, Array.new(4) { quanta.pop }.tally)
      assert_equal [0, 0], rig.get('/props').json['loop'].values_at('busy', 'queued')
    end
  end

  def test_a_place_to_loop_is_lost_with_its_gpu
    open do |rig, *engines|
      looping(rig)
      engines.each(&:hold)
      a = ask(rig, 5, loop_passes: 3, max_tokens: 5)
      rig.wait_until { engines.sum { |e| e.requests.size } == 1 }
      gpu = engines.index { |e| e.requests.size == 1 }
      rig.post("/admin/gpus/#{gpu+1}/drain", '')
      # The one that runs there is in nobody's way.
      b = ask(rig, 5, loop_passes: 3, max_tokens: 5)
      rig.wait_until { engines[1-gpu].requests.size == 1 }
      assert_equal 'loop_busy', rig.chat('Hi', loop_passes: 3).error['code']
      engines.each(&:release)
      assert_equal [200, 200], [a, b].map { |t| t.value.code }
    end
  end
end
