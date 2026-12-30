require 'minitest/autorun'
require 'json'
require 'open3'
require 'tmpdir'
require_relative 'support/sim_server'

# What the scheduler, the router and the prompt cache make of a few fixed
# workloads on simulated GPUs (support/sim_server.rb). The bounds leave some
# room on the worse side and none on the better: a change that crosses one uses
# the cards less well, and is either a mistake or worth a new bound and a line
# that says why. SHOW=1 prints the numbers.
class SimRegressionTest < Minitest::Test
  # Short stages and replies, so that a few minutes hold enough of them.
  SMALL = {reply: [500, 0.8], system: [6000, 0.4], brief: [3000, 0.5], task: [6000, 0.6], tool: [900, 0.8], think: 4.0,
           turns: 7, fan_out: 0.15}.freeze

  # Runs the block with a server and returns SimServer#summary: of the seconds
  # after warm, or of everything the block waited for.
  def simulate(shape, seconds: nil, warm: 0, **options)
    summary = nil
    _, log = capture_io do
      SimServer.engine do
        VirtualClock.run do |clock|
          server = SimServer.new(shape, **options)
          yield server, clock
          if seconds
            sleep warm
            server.start_counting
            sleep seconds
          end
          summary = server.summary
          clock.finish
        end
      end
    end
    refute_match(/failed|could not/, log)
    puts "\n#{name}: #{summary}" if ENV['SHOW']
    summary
  end

  def runs(count, shape, seconds: 240, **options)
    simulate(shape, warm: 60, seconds: seconds, seed: 1, **options) { |server, _| AgentWorkload.new(server, count, seed: 1, **SMALL).start }
  end

  def tokens(seed, size) = Random.new(seed).then { |rng| Array.new(size) { rng.rand(SimTarget::VOCABULARY) } }

  # requests: [[prompt, reply length, key], ...], all at once.
  def together(server, requests)
    done = Thread::Queue.new
    requests.each do |ids, limit, key|
      Fiber.schedule { done << server.request(ids, limit, key: key) }
    end
    requests.map { done.pop }
  end

  def read_per_request(summary) = summary[:prefilled].fdiv(summary[:requests])

  def test_eight_runs_on_four_slots_a_gpu
    s = runs(8, [[4, 170_000]]*2)
    assert_operator s[:generated_a_second], :>=, 365   # 400
    assert_operator s[:rows_a_step], :>=, 3.05         # 3.28
    assert_operator read_per_request(s), :<=, 4600     # 4062
  end

  def test_twelve_runs_on_six_slots_a_gpu
    s = runs(12, [[6, 113_000]]*2)
    assert_operator s[:generated_a_second], :>=, 430   # 478
    assert_operator s[:rows_a_step], :>=, 4.75         # 5.06
    assert_operator read_per_request(s), :<=, 4500     # 3836
  end

  # A person who chats beside more runs than there are slots: an urgent message
  # waits for one of the requests that run, not for the line, and with a slot
  # held for it not at all.
  def test_an_urgent_chat_beside_a_full_server
    waits = [['normal', {}], ['high', {}], ['high', {reserve_slots: 1}]].map do |priority, options|
      s = simulate([[3, 170_000]]*2, warm: 60, seconds: 240, seed: 1, **options) do |server, _|
        AgentWorkload.new(server, 9, seed: 1, **SMALL).start
        ChatWorkload.new(server, priority: priority, every: 8.0, seed: 1).start
      end
      assert_operator s[:from]['chat'][:requests], :>=, 15
      s[:from]['chat'][:queue_ms].values_at(50, 95)
    end
    normal, urgent, reserved = waits
    assert_operator urgent[0], :<, normal[0]/2
    assert_operator urgent[1], :<, normal[1]
    assert_equal [0.0, 0.0], reserved
  end

  # While a slot is free, a priority is only a word.
  def test_priorities_change_nothing_without_a_line
    all = %w[normal high low].map do |priority|
      s = simulate([[4, 170_000]]*2, seconds: 120, seed: 1) do |server, _|
        AgentWorkload.new(server, 3, seed: 1, **SMALL, fan_out: 0).start
        ChatWorkload.new(server, priority: priority, every: 8.0, seed: 1).start
      end
      assert_equal 0.0, s[:queue_ms][99]
      s
    end
    assert_equal 1, all.uniq.size
  end

  # A reply that ends between two tokens, wherever its GPU is in a round for
  # several requests, leaves its slot and the others' whole: SimTarget raises
  # where a conversation goes on from a state it does not have.
  def test_a_reply_that_ends_early_leaves_the_slots_whole
    simulate([[4, 85_000]]) do |server, _|
      done = Thread::Queue.new
      4.times do |i|
        Fiber.schedule do
          ids = tokens(i, 3000*(i+1))
          6.times { |turn| ids += server.request(ids, 200, key: i.to_s, ends: 20 + 7*i + turn).tokens + tokens(i, 100) }
          done << i
        end
      end
      assert_equal [0, 1, 2, 3], Array.new(4) { done.pop }.sort
      assert_equal (0..3).flat_map { |i| (0..5).map { |turn| 20 + 7*i + turn } }.sort, server.records.map { |r| r[:generated_tokens] }.sort
      assert_operator server.records.map { |r| r[:cached_tokens] }.sort[6], :>, 0
    end
  end

  # Without a grid, a shorter turn shortens how long a prompt holds up replies,
  # and reads the same tokens.
  def test_a_shorter_prefill_turn
    whole, half = [nil, 4096].map do |turn|
      simulate([[4, 85_000]], stable: nil, prefill_turn: turn) do |server, _|
        together(server, [*Array.new(3) { |i| [tokens(i, 100), 3000, i.to_s] }, [tokens(9, 60_000), 10, 'long']])
      end
    end
    assert_equal whole[:prefilled], half[:prefilled]
    assert_operator whole[:stall_ms][95], :>, 1900
    assert_operator half[:stall_ms][95], :<, 1100
    assert_in_delta whole[:seconds], half[:seconds], whole[:seconds]*0.01
  end

  # Six subagents of one stage at once: the same key, and a long opening that
  # nobody has read yet. All six read it (the least would be 36,000 tokens).
  def test_a_fan_out_with_one_key
    opening = tokens(1, 24_000)
    s = simulate([[4, 170_000]]*2) do |server, _|
      together(server, Array.new(6) { |i| [opening + tokens(10+i, 2000), 400, 'stage'] })
    end
    assert_equal 6, s[:requests]
    assert_operator s[:prefilled], :<=, 156_000
    assert_operator s[:seconds], :<=, 26
  end

  # The costs, through the engine's own decode loops, give back the rates they
  # were taken from.
  def test_the_measured_rates_come_out
    prompts = Array.new(8) { |i| tokens(i, 100) }
    rate = lambda do |rows, **options|
      s = simulate([[8, 85_000]], **options) { |server, _| together(server, prompts.first(rows).map { |ids| [ids, 3000, nil] }) }
      s[:generated_a_second]
    end
    assert_in_delta 220, rate.(1), 12
    {2 => 278, 3 => 346, 4 => 420}.each { |rows, measured| assert_in_delta measured, rate.(rows, batch_speculate: false), measured*0.03 }
    # Batch speculation: 5% more over a day's mix.
    assert_in_delta 1.05, rate.(3)/346, 0.03
    assert_in_delta 8000/(9.5 + 4*1.2), rate.(8, costs: SimCosts.new(row_ms: 1.2)), 20
  end

  # Where each request's time went adds up, with parking and batch
  # speculation. On this clock, where only GPU work takes time, exactly.
  def test_the_time_of_every_request_is_accounted_for
    accounts = nil
    simulate([[3, 170_000]]*2) do |server, _|
      AgentWorkload.new(server, 9, seed: 2, **SMALL).start
      sleep 180
      assert_equal server.records.size, server.accounts.size
      assert_operator server.accounts.size, :>, 80
      server.records.zip(server.accounts) do |record, account|
        assert_in_delta record[:duration_ms], account[:duration_ms], 1e-6
        assert_in_delta record[:first_token_ms], account[:ttft_ms], 1e-6
      end
      accounts = server.accounts.dup
    end
    terms = %i[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms]
    accounts.each do |account|
      assert_in_delta account[:duration_ms], account.values_at(*terms).sum, 1e-6
      waited = account[:prefill_ms] - account[:prefill_own_ms] + account[:decode_ms] - account[:decode_own_ms]
      assert_in_delta waited, account.values_at(:blocked_setup_ms, :blocked_prefill_ms, :blocked_decode_ms).sum, 1e-6
      assert_equal !%w[live none].include?(account[:setup_path]), account.key?(:setup_bytes)
    end
    # The workload has all of it.
    (terms - %i[parse_ms move_ms tail_ms] + %i[blocked_setup_ms blocked_prefill_ms blocked_decode_ms]).each do |term|
      assert_operator accounts.sum { |account| account[term] }, :>, 0, term
    end
    assert(accounts.any? { |account| account[:stalls]&.any? { |_, _, cause| cause == 'prefill' } })
  end

  def test_the_same_input_gives_the_same_output
    first, again = Array.new(2) { runs(6, [[2, 170_000], [4, 60_000]], seconds: 60) }
    assert_equal first, again
  end

  # On cards of different shapes a conversation that outgrows its slot goes on
  # in a larger one.
  def test_a_conversation_moves_to_a_gpu_that_can_hold_it
    long = tokens(3, 30_000)
    replies = nil
    s = simulate([[2, 60_000], [4, 48_000]], reserve: 8000) do |server, _|
      # The first GPU, the only one with room for this, is busier at the start.
      Fiber.schedule { server.request(tokens(4, 45_000), 1000, key: 'other') }
      sleep 0.1
      first, = together(server, [[long, 200, 'k']])
      sleep 5
      replies = [first] + together(server, [[long + first.tokens + tokens(5, 15_000), 200, 'k']])
      assert_equal [0.0, true], (server.accounts.last(2).map { |account| account[:move_ms] }).then { |before, moved| [before, moved.positive?] }
      assert_nil server.request(tokens(6, 60_000), 10)
    end
    assert_equal [1, 0], (replies.map { |r| r.record[:gpu] })
    assert_equal 1, s[:moves]
    assert_operator replies.last.record[:cached_tokens], :>=, 28_000
    assert_equal 1, s[:too_long]
  end

  def test_the_clock_jumps_from_event_to_event
    log = []
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    clock = VirtualClock.run(finish: 5000) do |c|
      queue, lock, never = Thread::Queue.new, Mutex.new, ConditionVariable.new
      Fiber.schedule { sleep 2000; queue << :late }
      lock.synchronize { never.wait(lock, 500) }
      log << c.now
      log << [queue.pop, Process.clock_gettime(Process::CLOCK_MONOTONIC, :millisecond)]
      sleep 10_000
    end
    assert_equal [500.0, [:late, 2_000_000]], log
    assert_equal 5000, clock.now
    assert_operator Process.clock_gettime(Process::CLOCK_MONOTONIC) - started, :<, 60
    assert_raises(RuntimeError) { VirtualClock.run { Fiber.schedule { raise 'in a fiber' }; sleep 1 } }
  end

  # diagnostics/sim-replay on a request log: three turns of one key and
  # another key that opens the same way.
  def test_a_request_log_is_replayed
    lines = [[10, 'a', 9000, 0, nil, 'none'], [40, 'a', 12_000, 9100, 9100, 'live'], [70, 'a', 13_000, 12_000, nil, 'live'], [41, 'b', 8000, 0, nil, 'none']]
    lines = lines.each_with_index.map do |(ended, key, prompt, cached, diverged, path), i|
      JSON.generate({t: 1_700_000_000 + ended, type: 'request', id: "r#{i}", key: key, prompt_tokens: prompt, cached_tokens: cached, cache_diverged_at: diverged,
                     generated_tokens: 300, duration_ms: 5000, cache_path: path}.compact)
    end
    lines << JSON.generate(t: 1_700_000_050, type: 'snapshot') << 'broken'
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, 'requests.jsonl'), lines.join("\n"))
      command = [RbConfig.ruby, File.expand_path('../diagnostics/sim-replay', __dir__)]
      out, status = Open3.capture2e(*command, '--json', '--slots', '2x40000', File.join(dir, 'requests.jsonl'))
      assert status.success?, out
      result = JSON.parse(out)
      assert_equal 4, result['requests']
      # The second turn resumes at 8192, the third at 10,240 or later.
      assert_operator result['prefilled'], :<=, 9000 + 4000 + 3000 + 8000
      assert_in_delta 60, result['seconds'], 10
      out, status = Open3.capture2e(*command, '--follow', '--slots', '1x40000', File.join(dir, 'requests.jsonl'))
      assert status.success?, out
      assert_match(/SIMULATED: 1x40000 \+ 1x40000, 4 logged requests/, out)
      out, status = Open3.capture2e(*command)
      refute status.success?
      assert_match(/Usage/, out)
    end
  end
end
