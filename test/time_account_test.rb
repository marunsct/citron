require 'minitest/autorun'
require_relative 'support/sim_server'

# Where the time of a request goes (TimeAccount), measured by the real slot
# scheduler on a virtual clock, where work takes exactly as long as it sleeps.
class TimeAccountTest < Minitest::Test
  TERMS = %i[parse_ms queue_ms move_ms gpu_wait_ms setup_ms prefill_ms decode_ms tail_ms].freeze
  BLOCKED = %i[blocked_setup_ms blocked_prefill_ms blocked_decode_ms].freeze

  # Runs the block with a scheduler of so many slots; returns its value.
  def scheduled(slots, **options)
    result = nil
    VirtualClock.run do |clock|
      result = yield SimServer.fibers { Citron::SlotScheduler.new(slots, **options) }
      clock.finish
    end
    result
  end

  def now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

  def timings(wait: 0)
    Citron::Timings.new.tap do |t|
      t.arrived(now)
      t.enqueued(now)
      t.granted(wait)
    end
  end

  # All jobs at once, each [timings, seconds until it arrives, work]; returns
  # their accounts, taken as the server does when the work is done.
  def together(scheduler, jobs)
    done = Thread::Queue.new
    jobs.each_with_index do |(after, work), i|
      Fiber.schedule do
        sleep after
        t = timings
        scheduler.run(:same, ->(pause, _) { work.call(t, pause) }, meter: t)
        done << [i, t.account, t]
      end
    end
    jobs.map { done.pop }.sort_by(&:first).map { |_, *rest| rest }
  end

  def assert_adds_up(account)
    assert_in_delta account[:duration_ms], account.values_at(*TERMS).sum, 1e-6
    # Whatever was not its own time was another request's.
    waited = account[:prefill_ms] - account[:prefill_own_ms] + account[:decode_ms] - account[:decode_own_ms]
    assert_in_delta waited, account.values_at(*BLOCKED).sum, 1e-6
  end

  def test_the_wait_for_the_gpu_thread_and_the_setup_are_told_apart
    accounts = scheduled(2) do |s|
      together(s, [[0, ->(t, _) { t.start_prompt(100, 0); sleep 0.5; t.finish_prompt; t.record_token }],
                   [0.1, lambda do |t, _|
                     sleep 0.3
                     t.start_prompt(1, 99)
                     sleep 0.05
                     t.finish_prompt
                     t.record_token
                   end]])
    end.map(&:first)
    accounts.each { |account| assert_adds_up(account) }
    first, second = accounts
    assert_in_delta 500, first[:prefill_own_ms]
    assert_in_delta 400, second[:gpu_wait_ms]
    assert_in_delta 300, second[:setup_ms]
    assert_in_delta 50, second[:prefill_ms]
    assert_in_delta 750, second[:ttft_ms]
    assert_equal 0, second[:decode_ms]
  end

  # Three requests decode in shared steps while a fourth reads a long prompt.
  def test_every_row_of_a_shared_step_counts_the_whole_step
    step = Object.new
    def step.call = sleep(0.01)
    decode = lambda do |t, pause|
      t.start_prompt(1, 0)
      t.finish_prompt
      t.record_token
      40.times { pause.call(step); t.record_token }
    end
    read = lambda do |t, pause|
      sleep 0.02
      t.start_prompt(300, 0)
      3.times { |i| sleep 0.3; t.advance_prompt(100); pause.call if i < 2 }
      t.finish_prompt
      t.record_token
    end
    *rows, reader = scheduled(4, quantum: 10) { |s| together(s, [[0, decode], [0, decode], [0, decode], [0.1, read]]) }.map(&:first)
    [*rows, reader].each { |account| assert_adds_up(account) }
    rows.each do |account|
      assert_in_delta 400, account[:decode_own_ms]
      assert_in_delta 1320, account[:decode_ms]
      assert_in_delta 3, account[:rows_mean], 0.1 # The first step had fewer.
      assert_in_delta 20, account[:blocked_setup_ms]
      assert_in_delta 900, account[:blocked_prefill_ms]
      assert_equal 0, account[:blocked_decode_ms]
      # The steps went on for a quantum between the three chunks.
      assert_equal [%w[prefill prefill prefill], [320, 300, 300]], [account[:stalls].map(&:last), account[:stalls].map { |_, ms, _| ms.round }]
      # The row that arrived first began a step earlier.
      assert_includes [[110, 530, 930], [100, 520, 920]], account[:stalls].map { |at, _, _| at.round }
      assert_equal [3, 920], [account[:stall_n], account[:stalled_ms].round]
      assert_equal 42, account[:context_peak]
    end
    assert_in_delta 900, reader[:prefill_own_ms]
    assert_in_delta 200, reader[:blocked_decode_ms]
  end

  # A turn that ends the reply, and the wait for it, are no decoding.
  def test_what_follows_the_last_token_is_the_tail
    ends = lambda do |t, pause|
      t.start_prompt(1, 0)
      t.finish_prompt
      2.times { sleep 0.1; t.record_token }
      sleep 0.03
      # A newcomer's first turn comes after the next one of those that run.
      2.times { pause.call }
      sleep 0.02
    end
    other = ->(t, _) { t.start_prompt(1, 0); sleep 0.4; t.finish_prompt }
    (account, t), = scheduled(2) { |s| together(s, [[0, ends], [0.01, other]]) }
    assert_adds_up(account)
    assert_equal [200, 200, 450], account.values_at(:decode_ms, :decode_own_ms, :tail_ms).map(&:round)
    assert_equal [0, 0, 0], account.values_at(*BLOCKED)
    refute account.key?(:stalls)
    assert_empty t.stalls
  end

  def test_only_the_longest_stalls_are_listed
    works = [lambda do |t, pause|
      t.start_prompt(1, 0)
      t.finish_prompt
      t.record_token
      12.times { pause.call; t.record_token }
    end, lambda do |t, pause|
      12.times { |i| sleep 0.3 + i/100.0; pause.call }
      t.start_prompt(1, 0)
      t.finish_prompt
    end]
    (account, t), = scheduled(2) { |s| together(s, [0.01, 0].zip(works)) }
    assert_adds_up(account)
    assert_equal 8, account[:stalls].size
    assert_equal account[:stalls].sort, account[:stalls]
    assert_equal (4..11).map { |i| 300+10*i }, account[:stalls].map { |_, ms, _| ms.round }
    assert_equal ['setup'], account[:stalls].map(&:last).uniq
    assert_equal [10, 10], [account[:stall_n], t.stalls.size]
  end

  def test_an_account_can_be_read_in_any_phase
    VirtualClock.run do
      t = Citron::Timings.new
      gpu = Citron::GpuTime.new
      phases = []
      look = lambda do
        assert_in_delta t.account[:duration_ms], t.account.values_at(*TERMS).sum, 1e-6
        live = t.live
        phases << live.values_at(:phase, :phase_ms)
      end
      t.arrived(now)
      sleep 0.001
      t.enqueued(now)
      sleep 0.002
      look.()
      t.granted(2)
      sleep 0.003
      look.()
      t.moving { sleep 0.004; look.() }
      sleep 0.005
      t.turn(now, gpu)
      sleep 0.006
      look.()
      t.start_prompt(10, 5)
      sleep 0.007
      look.()
      assert_equal [0, 5], t.to_h.values_at(:prompt_n, :cache_n)
      t.advance_prompt(4)
      assert_equal 4, t.to_h[:prompt_n]
      t.finish_prompt
      2.times { sleep 0.008; t.record_token }
      look.()
      sleep 0.009
      t.rest(now)
      assert_equal [['queued', 2], ['waiting_gpu', 3], ['moving', 4], ['restoring', 6], ['prefill', 7], ['decode', 16]], phases
      assert_equal [1, 2, 4, 8, 6, 7, 16, 9], t.account.values_at(*TERMS).map(&:round)
      assert_equal [6, 7, 25], [gpu.setup, gpu.prefill, gpu.decode].map(&:round)
    end
  end

  # A request that lost its GPU: its wait covers the lost run.
  def test_the_time_of_a_lost_run_is_kept
    VirtualClock.run do
      first = Citron::Timings.new
      first.arrived(now)
      sleep 0.01
      enqueued = now
      first.enqueued(enqueued)
      sleep 0.02
      first.granted(20)
      sleep 0.03
      first.turn(now, Citron::GpuTime.new)
      sleep 0.04
      first.rest(now)
      second = first.again
      assert_equal 'queued', second.live[:phase]
      sleep 0.05
      second.granted(now-enqueued)
      account = second.account
      assert_equal [150, 10, 140, 70, 40], account.values_at(:duration_ms, :parse_ms, :queue_ms, :lost_ms, :lost_own_ms).map(&:round)
      assert_in_delta account[:duration_ms], account.values_at(*TERMS).sum, 1e-6
    end
  end
end
