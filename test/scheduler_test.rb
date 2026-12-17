require 'minitest/autorun'
require_relative '../lib/citron/scheduler'

class SchedulerTest < Minitest::Test
  def wait_until(timeout = 2)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + timeout
    until yield
      flunk 'timed out' if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.005
    end
  end

  def test_runs_in_arrival_order_one_at_a_time
    s = Citron::Scheduler.new(depth: 8, poll: 0.01)
    gate = Queue.new
    order, running, peak = [], 0, 0
    lock = Mutex.new
    first = s.enqueue
    holder = Thread.new { first.run { gate.pop } }
    wait_until { s.busy? }
    # Enqueue in a known order, then start the waiters in reverse.
    tickets = Array.new(5) { s.enqueue }
    threads = tickets.each_with_index.to_a.reverse.map do |ticket, i|
      Thread.new do
        ticket.run do
          lock.synchronize { running += 1; peak = [peak, running].max }
          sleep 0.01
          lock.synchronize { order << i; running -= 1 }
        end
      end
    end
    wait_until { s.queued == 5 }
    assert_equal [0, 4], [s.position(tickets[0]), s.position(tickets[4])]
    gate << :go
    [holder, *threads].each(&:join)
    assert_equal [0, 1, 2, 3, 4], order
    assert_equal 1, peak
    refute s.busy?
  end

  def test_full_queue_refuses_new_requests
    s = Citron::Scheduler.new(depth: 2, poll: 0.01)
    gate = Queue.new
    active = s.enqueue
    holder = Thread.new { active.run { gate.pop } }
    wait_until { s.busy? }
    waiting = [s.enqueue, s.enqueue]
    assert_raises(Citron::Scheduler::Full) { s.enqueue }
    # Leaving the line frees a place.
    waiting.first.cancel
    waiting << s.enqueue
    gate << :go
    holder.join
    waiting.drop(1).each { |t| t.run {} }
    refute s.busy?
    assert_equal 0, s.queued
  end

  def test_zero_depth_only_admits_idle_server
    s = Citron::Scheduler.new(depth: 0)
    t = s.enqueue
    assert_raises(Citron::Scheduler::Full) { s.enqueue }
    t.run {}
    s.enqueue.run {}
  end

  def test_disconnected_client_leaves_the_queue
    s = Citron::Scheduler.new(depth: 4, poll: 0.01)
    gate = Queue.new
    active = s.enqueue
    holder = Thread.new { active.run { gate.pop } }
    wait_until { s.busy? }
    gone = false
    quitter, next_up = s.enqueue, s.enqueue
    positions = []
    ran = []
    t1 = Thread.new do
      quitter.run(cancelled: -> { gone }, on_position: ->(n) { positions << n }) { ran << :quitter }
    rescue Citron::Scheduler::Cancelled
      ran << :cancelled
    end
    t2 = Thread.new { next_up.run { ran << :next } }
    wait_until { positions == [0] }
    gone = true
    t1.join
    assert_nil s.position(quitter)
    assert_equal 0, s.position(next_up)
    gate << :go
    [holder, t2].each(&:join)
    assert_equal %i[cancelled next], ran
  end

  def test_unclaimed_ticket_expires
    s = Citron::Scheduler.new(depth: 4, poll: 0.01, claim_timeout: 0.05)
    s.enqueue # A response that never started.
    started = s.enqueue
    done = false
    Thread.new { started.run { done = true } }.join(2)
    assert done
  end

  def test_slot_is_freed_after_an_error
    s = Citron::Scheduler.new
    assert_raises(RuntimeError) { s.enqueue.run { raise 'boom' } }
    refute s.busy?
    assert_equal :ok, s.enqueue.run { :ok }
  end

  def test_reports_position_changes
    s = Citron::Scheduler.new(depth: 4, poll: 0.01)
    gate = Queue.new
    active = s.enqueue
    holder = Thread.new { active.run { gate.pop } }
    wait_until { s.busy? }
    a, b = s.enqueue, s.enqueue
    seen = []
    ta = Thread.new { a.run { sleep 0.02 } }
    tb = Thread.new { b.run(on_position: ->(n) { seen << n }) {} }
    wait_until { seen == [1] }
    gate << :go
    [holder, ta, tb].each(&:join)
    assert_equal [1, 0], seen
  end
end
