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

  # A request that needs a slot in one group lets later ones use the other,
  # and is first again as soon as any slot is freed.
  def test_a_passable_request_does_not_hold_up_those_behind_it
    s = Citron::Scheduler.new(slots: [1, 1], depth: 8, poll: 5)
    gates = Array.new(2) { Queue.new }
    order = Queue.new
    any = ->(free) { free.first.first }
    holder = s.enqueue
    holding = Thread.new { holder.run(choose: ->(_) { 1 }) { gates[1].pop } }
    wait_until { s.active(1) == 1 }
    picky = s.enqueue(passable: true)
    waiting = Thread.new { picky.run(choose: ->(free) { 1 if free.to_h.key?(1) }) { |g| order << [:picky, g] } }
    wait_until { picky.declined }
    2.times do |i|
      ticket = s.enqueue
      ticket.run(choose: any) { |g| order << [i, g] }
    end
    assert_equal [[0, 0], [1, 0]], Array.new(2) { order.pop }
    # Behind it again: both groups are full when the next one queues.
    blocker = s.enqueue
    blocking = Thread.new { blocker.run(choose: any) { gates[0].pop } }
    wait_until { s.active == 2 }
    late = s.enqueue
    later = Thread.new { late.run(choose: any) { |g| order << [:late, g] } }
    gates[1] << :go
    assert_equal [:picky, 1], order.pop
    assert_equal :late, order.pop.first
    gates[0] << :go
    [holding, waiting, blocking, later].each(&:join)
    refute s.busy?
    # An ordinary request still holds its place.
    refute s.enqueue.passable
  end

  def test_usage_adds_up_the_time_slots_were_taken_and_requests_waited
    time = 100.0
    s = Citron::Scheduler.new(slots: [1, 2], depth: 8, poll: 0.01, clock: -> { time })
    gates = Array.new(5) { Queue.new }
    threads = []
    # Holds a slot of group until its gate opens.
    hold = lambda do |i, group|
      ticket = s.enqueue
      threads << Thread.new { ticket.run(choose: ->(free) { group if free.to_h.key?(group) }) { gates[i].pop } }
    end
    time += 5
    hold.(0, 0)
    wait_until { s.active == 1 }
    time += 10 # one slot of group 0
    hold.(1, 1)
    hold.(2, 1)
    wait_until { s.active == 3 }
    time += 100 # all three
    hold.(3, 1)
    hold.(4, 1)
    wait_until { s.queued == 2 }
    assert_equal 2, s.usage[:queue_peak]
    time += 1000 # and two waiting
    gates[1] << :go
    wait_until { s.queued == 1 }
    time += 10_000 # and one
    s.disable(0)
    time += 100_000 # the only GPU left is full
    used = s.usage(reset: true)
    assert_equal({slot_seconds: [111_115.0, 222_230.0], busy_slot_seconds: [111_110.0, 222_200.0], full_seconds: [111_110.0, 111_100.0], all_full_seconds: 111_100.0,
                  queue_seconds: 112_000.0, queue_peak: 2}, used)
    # The peak starts again from those that wait still.
    assert_equal 1, s.usage[:queue_peak]
    [0, 2, 3, 4].each { |i| gates[i] << :go }
    threads.each(&:join)
    assert_equal 0, s.usage(reset: true).then { s.usage[:queue_peak] }
    time += 1
    assert_equal used.slice(:queue_seconds, :busy_slot_seconds), s.usage.slice(:queue_seconds, :busy_slot_seconds)
    # Out of service and empty, the slots of group 0 are not there to be used.
    assert_equal [used[:slot_seconds][0], used[:slot_seconds][1]+2], s.usage[:slot_seconds]
    s.disable(1)
    time += 1
    assert_equal used[:all_full_seconds], s.usage[:all_full_seconds]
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

  # Whoever was let in to start at once does, though a more urgent request
  # comes before it has: that one is refused where nobody may wait.
  def test_zero_depth_with_priorities
    s = Citron::Scheduler.new(slots: 2, depth: 0)
    low = s.enqueue(priority: 'low')
    high = s.enqueue(priority: 'high')
    %w[high normal low].each { |p| assert_raises(Citron::Scheduler::Full) { s.enqueue(priority: p) } }
    assert_equal 0, s.queued
    done = Queue.new
    threads = [high, low].map { |ticket| Thread.new { ticket.run { done.pop } } }
    wait_until { s.active == 2 }
    2.times { done << true }
    threads.each(&:join)
    # The reserved slot is free whatever the others do.
    s = Citron::Scheduler.new(slots: 2, depth: 0, reserve: 1)
    s.enqueue
    assert_raises(Citron::Scheduler::Full) { s.enqueue }
    s.enqueue(priority: 'high')
    assert_raises(Citron::Scheduler::Full) { s.enqueue(priority: 'high') }
    assert_equal 0, s.queued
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
  def test_groups_hand_out_the_slot_the_chooser_picks
    s = Citron::Scheduler.new(slots: [1, 2], depth: 4, poll: 0.01)
    assert_equal 3, s.slots
    seen = []
    # Prefer group 1 while it has room, as a router would for a less busy GPU.
    choose = ->(free) { seen << free; free.map(&:first).include?(1) ? 1 : free.first.first }
    gates = Array.new(3) { Queue.new }
    groups = Queue.new
    threads = gates.map do |gate|
      ticket = s.enqueue
      Thread.new { ticket.run(choose: choose) { |g| groups << g; gate.pop } }
    end
    picked = Array.new(3) { groups.pop }
    assert_equal [1, 1, 0], picked
    assert_equal [[[0, 0], [1, 0]], [[0, 0], [1, 1]], [[0, 0]]], seen
    assert_equal [1, 2], [s.active(0), s.active(1)]
    gates.each { |g| g << :go }
    threads.each(&:join)
    assert_equal [0, 0], [s.active(0), s.active(1)]
  end

  def test_head_waits_while_the_chooser_declines
    s = Citron::Scheduler.new(slots: [1, 1], depth: 4, poll: 5)
    ready = false
    ran = Queue.new
    ticket = s.enqueue
    t = Thread.new { ticket.run(choose: ->(free) { ready ? free.last.first : nil }) { |g| ran << g } }
    sleep 0.05
    assert ran.empty?
    assert_equal 0, s.position(ticket)
    ready = true
    s.changed # Wakes the head at once, well before the 5 s poll.
    assert_equal 1, ran.pop
    t.join
  end

  def test_disabled_groups_neither_take_requests_nor_count_as_room
    s = Citron::Scheduler.new(slots: [1, 1], depth: 0, poll: 0.01)
    s.disable(0)
    gate, picked = Queue.new, Queue.new
    first = s.enqueue
    holder = Thread.new { first.run { |g| picked << g; gate.pop } }
    assert_equal 1, picked.pop
    assert_raises(Citron::Scheduler::Full) { s.enqueue }
    gate << :go
    holder.join
    s.disable(1)
    assert_raises(Citron::Scheduler::Unavailable) { s.enqueue }
  end

  def test_a_waiting_request_fails_when_every_group_is_disabled
    s = Citron::Scheduler.new(slots: [1], depth: 2, poll: 0.01)
    ticket = s.enqueue
    t = Thread.new { ticket.run(choose: ->(_) { nil }) {} }
    wait_until { s.position(ticket) == 0 }
    s.disable(0)
    assert_raises(Citron::Scheduler::Unavailable) { t.join }
    assert_nil s.position(ticket)
  end

  def test_a_group_comes_back_into_service
    s = Citron::Scheduler.new(slots: [1, 1], depth: 2, poll: 5)
    s.disable(0)
    gate, picked = Queue.new, Queue.new
    first, second = s.enqueue, s.enqueue
    a = Thread.new { first.run { |g| picked << g; gate.pop } }
    assert_equal 1, picked.pop
    b = Thread.new { second.run { |g| picked << g } }
    wait_until { s.queued == 1 }
    s.enable(0) # Wakes the waiting request at once, well before the 5 s poll.
    assert_equal 0, picked.pop
    gate << :go
    [a, b].each(&:join)
    assert_equal 0, s.active
  end

  # A request that lost its GPU goes ahead of those that never ran, however
  # long the line, and behind others that lost theirs before it.
  def test_a_request_that_runs_again_goes_to_the_front
    s = Citron::Scheduler.new(slots: [1], depth: 2, poll: 0.01, claim_timeout: 0.05)
    gate, order = Queue.new, Queue.new
    lost = Array.new(2) { s.enqueue.tap { |t| t.run {} } }
    holder = s.enqueue
    holding = Thread.new { holder.run { gate.pop } }
    wait_until { s.active == 1 }
    fresh = Array.new(2) { s.enqueue }
    waiting = fresh.each_with_index.map { |t, i| Thread.new { t.run { order << [:new, i] } } }
    assert_raises(Citron::Scheduler::Full) { s.enqueue }
    sleep 0.06 # Older than a ticket that is never claimed may get.
    again = lost.map { |t| s.requeue(t) }
    assert_equal [0, 1, 2, 3], [*again, *fresh].map { |t| s.position(t) }
    assert_equal 4, s.queued
    waiting += again.each_with_index.map { |t, i| Thread.new { t.run { order << [:again, i] } } }
    gate << :go
    [holding, *waiting].each(&:join)
    assert_equal [[:again, 0], [:again, 1], [:new, 0], [:new, 1]], Array.new(4) { order.pop }
    # The wait counts from the first time in line.
    assert_operator again.first.wait_ms, :>=, 60
    s.disable(0)
    assert_raises(Citron::Scheduler::Unavailable) { s.requeue(lost.first) }
    s.close
    assert_raises(Citron::Scheduler::Closed) { s.requeue(lost.first) }
  end

  # The slot of a GPU that still loads is free, but a request waits for it.
  def test_requests_that_turned_the_free_slots_down_count_as_queued
    s = Citron::Scheduler.new(slots: [2, 2], depth: 8, poll: 0.01)
    assert_equal 0, s.tap(&:enqueue).queued # It can start at once.
    s = Citron::Scheduler.new(slots: [2, 2], depth: 8, poll: 0.01)
    ready = false
    threads = Array.new(3) { s.enqueue }.map { |t| Thread.new { t.run(choose: ->(free) { free.first.first if ready }) {} } }
    wait_until { s.queued == 3 }
    ready = true
    threads.each(&:join)
    # A request for a looped place waits alone: those behind it may start.
    looped = s.enqueue(passable: true)
    waiting = Thread.new { looped.run(choose: ->(free) { free.first.first unless ready }) {} }
    wait_until { s.queued == 1 }
    s.enqueue
    assert_equal 1, s.queued
    ready = false
    waiting.join
  end

  def test_estimates_the_wait_from_how_long_slots_are_held
    s = Citron::Scheduler.new(slots: [1, 1], depth: 8)
    assert_nil s.estimate
    s.enqueue.run { sleep 0.1 }
    3.times { s.enqueue }
    assert_in_delta 0.15, s.estimate, 0.05
    s.disable(0)
    assert_in_delta 0.3, s.estimate, 0.1
    assert_in_delta 0.1, s.estimate(1), 0.05
    s.disable(1)
    assert_nil s.estimate
  end

  # A scheduler whose slots are all taken: yields it, a proc that queues a
  # request which logs its name when it runs, and one that frees a slot.
  def crowded(slots: 1, holders: 'normal', **options)
    s = Citron::Scheduler.new(slots: slots, depth: 100, poll: 0.01, **options)
    gates, threads, order = Queue.new, [], Queue.new
    hold = lambda do |priority = holders|
      busy = s.active
      ticket = s.enqueue(priority: priority)
      threads << Thread.new { ticket.run { gates.pop } }
      wait_until { s.active == busy+1 }
    end
    (Array(slots).sum - options.fetch(:reserve, 0)).times { hold.call }
    add = lambda do |name, priority = 'normal', **rest, &work|
      ticket = s.enqueue(priority: priority)
      threads << Thread.new { ticket.run(**rest) { |g| order << name; work&.call(g) } }
      ticket
    end
    yield s, add, -> { gates << :go }, order, hold
  ensure
    100.times { gates << :go }
    threads.each { |t| t.join(5) or flunk 'a request never ran' }
    refute s.busy?
    assert_equal [0]*s.groups.size, s.instance_variable_get(:@ordinary)
  end

  def taken(order) = Array.new(order.size) { order.pop }

  def test_the_urgent_go_first_and_each_priority_in_arrival_order
    crowded do |s, add, free, order|
      tickets = %w[normal low high normal low high].each_with_index.map { |p, i| add.call([p, i], p) }
      assert_equal [2, 4, 0, 3, 5, 1], tickets.map { |t| s.position(t) }
      assert_equal 6, s.queued
      free.call
      wait_until { order.size == 6 }
      assert_equal [['high', 2], ['high', 5], ['normal', 0], ['normal', 3], ['low', 1], ['low', 4]], taken(order)
    end
    assert_raises(ArgumentError) { Citron::Scheduler.new.enqueue(priority: 'urgent') }
  end

  # One priority for all, whichever, is a line in arrival order at any age.
  def test_requests_of_one_priority_keep_arrival_order
    %w[high normal low].each do |priority|
      crowded(age_limit: 0.02) do |s, add, _, _|
        tickets = Array.new(20) { |i| sleep 0.002; add.call(i, priority) }
        20.times do
          assert_equal (0...20).to_a, tickets.map { |t| s.position(t) }
          sleep 0.003
        end
      end
    end
  end

  # Urgent requests that keep coming do not hold up one that has waited for
  # the age limit: only those that came before it still go first.
  def test_nobody_waits_for_ever
    crowded(age_limit: 0.2) do |s, add, free, order|
      low = add.call(:low, 'low')
      flood = Thread.new do
        60.times do |i|
          add.call(i, 'high') { sleep 0.01 }
          sleep 0.01
        end
      end
      wait_until { s.queued > 5 }
      free.call
      flood.join
      wait_until(5) { order.size == 61 }
      ran = taken(order)
      assert_operator ran.index(:low), :>, 3
      assert_operator low.wait_ms, :>=, 200
      # The two thirds that came after that still wait.
      assert_operator ran.index(:low), :<, 50
      assert_equal (0...60).to_a, ran - [:low]
    end
    # Without an age to wait for, priorities change nothing.
    crowded(age_limit: 0) do |s, add, _, _|
      tickets = %w[low high normal high].map { |p| add.call(p, p) }
      assert_equal [0, 1, 2, 3], tickets.map { |t| s.position(t) }
    end
  end

  def test_a_request_that_runs_again_goes_before_urgent_ones
    crowded do |s, add, free, _|
      lost = s.enqueue(priority: 'low')
      lost.cancel
      urgent = add.call(:urgent, 'high')
      again = s.requeue(lost)
      assert_equal [0, 1], [again, urgent].map { |t| s.position(t) }
      later = add.call(:later, 'high')
      assert_equal [0, 1, 2], [again, urgent, later].map { |t| s.position(t) }
      free.call
      again.run {}
    end
  end

  # An urgent request is refused for those ahead of it, not for the others.
  def test_a_full_line_has_room_for_more_urgent_requests
    s = Citron::Scheduler.new(slots: [1], depth: 2)
    3.times { s.enqueue }
    [%w[normal], %w[low]].each { |p,| assert_raises(Citron::Scheduler::Full) { s.enqueue(priority: p) } }
    3.times { s.enqueue(priority: 'high') }
    assert_raises(Citron::Scheduler::Full) { s.enqueue(priority: 'high') }
    assert_equal 5, s.queued
  end

  # The place in line of a request that others overtake shows at once.
  def test_those_who_are_overtaken_see_their_new_place
    s = Citron::Scheduler.new(depth: 9, poll: 5)
    gate, seen = Queue.new, Queue.new
    first = s.enqueue
    holder = Thread.new { first.run { gate.pop } }
    wait_until { s.busy? }
    slow = s.enqueue
    waiting = Thread.new { slow.run(on_position: ->(n) { seen << n }) {} }
    assert_equal 0, seen.pop
    urgent = s.enqueue(priority: 'high')
    assert_equal 1, seen.pop
    gate << :go
    urgent.run {}
    [holder, waiting].each(&:join)
  end

  def test_reserved_slots_are_for_urgent_requests
    crowded(slots: [2, 2], reserve: 1) do |s, add, free, order, hold|
      assert_equal 3, s.active
      waiting = Array.new(3) { |i| add.call(i, i == 2 ? 'low' : 'normal') }
      sleep 0.05
      assert_equal [3, 3, 0], [s.active, s.queued, order.size]
      # A free slot that is not for them is no reason to be refused earlier or
      # later, and an urgent request passes them all.
      gate = Queue.new
      add.call(:urgent, 'high') { gate.pop }
      assert_equal :urgent, order.pop
      assert_equal 0, s.position(waiting.first)
      # A slot that an ordinary request gives back goes to the next of them,
      # though the reserved one is taken.
      free.call
      wait_until { order.size == 3 }
      assert_equal [0, 1, 2], taken(order)
      gate << :go
      wait_until { s.active == 2 }
      # An urgent request in one of the other slots leaves the reserve to
      # whoever comes next: never more than three ordinary ones run.
      hold.call('normal')
      hold.call('high')
      late = add.call(:late)
      sleep 0.03
      assert_equal [4, 0], [s.active, s.position(late)]
    end
  end

  # An aged request is no urgent one: the reserve stays what it is.
  def test_the_reserve_with_requests_that_have_aged
    crowded(slots: 2, reserve: 1, age_limit: 0) do |s, add, free, order|
      add.call(:old)
      sleep 0.05
      assert_equal [1, 1], [s.active, s.queued]
      add.call(:urgent, 'high')
      assert_equal :urgent, order.pop
      assert_equal 1, s.queued
      free.call
      assert_equal :old, order.pop
    end
  end

  # While a GPU is out of service, the others keep the reserve but leave a slot
  # to the ordinary requests.
  def test_the_reserve_with_a_gpu_out_of_service
    s = Citron::Scheduler.new(slots: [2, 1], depth: 8, poll: 0.01, reserve: 1)
    s.disable(0)
    s.enqueue.run { |g| assert_equal 1, g }
    s.enable(0)
    s.disable(1)
    gate = Queue.new
    threads = Array.new(2) { s.enqueue }.map { |t| Thread.new { t.run { gate.pop } } }
    wait_until { s.active(0) == 1 }
    sleep 0.05
    assert_equal [1, 1], [s.active, s.queued]
    s.enable(1)
    wait_until { s.active == 2 }
    assert_equal 0, s.queued
    2.times { gate << :go }
    threads.each(&:join)
    [-1, 3].each { |n| assert_raises(ArgumentError) { Citron::Scheduler.new(slots: [2, 1], reserve: n) } }
  end

  # Requests that come, wait, change their mind, find their GPU busy, pass and
  # overtake one another at random: every one runs or is cancelled, the slots
  # and the reserve hold, and the counters agree.
  def test_a_random_crowd
    rng = Random.new(7)
    s = Citron::Scheduler.new(slots: [2, 3], depth: 500, poll: 0.005, reserve: 2, age_limit: 0.05)
    lock, running, most, ended = Mutex.new, [], 0, Hash.new(0)
    threads = Array.new(300) do |i|
      priority = Citron::Scheduler::PRIORITIES.sample(random: rng)
      only = rng.rand(3).then { |g| g if g < 2 }
      quits, hold = rng.rand(10).zero?, rng.rand*0.004
      sleep rng.rand*0.002
      ticket = s.enqueue(priority: priority, passable: !only.nil?)
      Thread.new do
        ticket.run(cancelled: -> { quits }, choose: ->(free) { only ? (only if free.to_h.key?(only)) : free.first.first }) do |group|
          lock.synchronize do
            running << [group, priority]
            most = [most, running.count { |_, p| p != 'high' }].max
            assert_operator running.count { |g, _| g == group }, :<=, [2, 3][group]
          end
          sleep hold
          lock.synchronize { running.delete_at(running.index([group, priority])) && ended[:ran] += 1 }
          s.changed if rng.rand(5).zero?
        end
      rescue Citron::Scheduler::Cancelled
        lock.synchronize { ended[:cancelled] += 1 }
      end
    end
    threads.each { |t| t.join(20) or flunk 'a request is stuck' }
    assert_equal 300, ended.values.sum
    assert_equal 3, most
    assert_equal [0, 0, [0, 0]], [s.active, s.queued, s.instance_variable_get(:@ordinary)]
  end
end
