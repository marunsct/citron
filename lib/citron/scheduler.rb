module Citron
  # Hands the GPU slots to requests in arrival order. A request takes a ticket
  # as soon as it is accepted, so a full queue can be refused before any
  # response has started, and then waits until it is first in line and a slot
  # is free. Each waiting request polls its own cancellation check, so a client
  # that disconnects while queued gives up its place without using the GPU.
  #
  # The slots may come in groups, one per model replica (GPU). The request at
  # the head of the line then takes a slot in whichever group its choose
  # block picks among those with a free slot; it never waits for a particular
  # group while another one could serve it.
  class Scheduler
    class Full < StandardError; end
    # Every group is disabled (no replica could load).
    class Unavailable < Full; end
    class Cancelled < StandardError; end
    # The server is shutting down (#close): no request starts any more.
    class Closed < Full; end

    # slots: a count, or an array of counts, one per group.
    # depth counts the requests that may wait while every slot is busy.
    # A ticket whose request never starts waiting (its response was dropped
    # before the body ran) loses its place after claim_timeout seconds.
    # clock: seconds, for #usage only.
    def initialize(slots: 1, depth: 8, poll: 0.25, claim_timeout: 10, clock: -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) })
      @groups = Array(slots)
      raise ArgumentError, 'slots must be positive' unless !@groups.empty? && @groups.all? { |n| n.is_a?(Integer) && n.positive? }
      raise ArgumentError, 'queue depth must be nonnegative' if depth.negative?
      @slots, @depth, @poll, @claim_timeout = @groups.sum, depth, poll, claim_timeout*1000.0
      @free = @groups.dup
      @disabled = Array.new(@groups.size, false)
      @waiting = []
      @lock = Mutex.new
      @changed = ConditionVariable.new
      @closed = false
      @hold_ms = nil
      @clock = clock
      @counted_at = clock.call
      @slot_seconds, @busy_seconds, @full_seconds = Array.new(3) { Array.new(@groups.size, 0.0) }
      @all_full_seconds = @queue_seconds = 0.0
      @queue_peak = 0
    end

    # How full the slots were since the start, in seconds that only grow, so
    # that the difference of two readings is exact for the time between:
    #   slot_seconds       slots in service or still in use, summed over time,
    #                      for each group: what busy_slot_seconds is a part of
    #   busy_slot_seconds  slots in use, summed over time, for each group
    #   full_seconds       time with every slot of a group in use
    #   all_full_seconds   time with no free slot in any group in service
    #   queue_seconds      waiting requests, summed over time
    # and queue_peak, the most that waited at once since a reading with
    # reset: true.
    def usage(reset: false)
      @lock.synchronize do
        count_time
        {slot_seconds: @slot_seconds.dup, busy_slot_seconds: @busy_seconds.dup, full_seconds: @full_seconds.dup,
         all_full_seconds: @all_full_seconds, queue_seconds: @queue_seconds, queue_peak: @queue_peak}.tap { @queue_peak = waiting if reset }
      end
    end

    # Refuse new requests and send the waiting ones away with Closed;
    # requests that hold a slot keep it until they finish.
    def close
      @lock.synchronize do
        change do
          @closed = true
          @waiting.clear
        end
        @changed.broadcast
      end
    end

    def closed? = @closed

    attr_reader :slots, :depth

    # Slots in each group.
    def groups = @groups.dup

    class Ticket
      attr_reader :enqueued_at, :again
      # passable: later requests may start while this one, though first in
      # line, can use none of the free slots (it needs one on a given GPU).
      # held: it has turned down a free slot, so it waits although one is free.
      attr_accessor :wait_ms, :claimed, :passable, :declined, :held

      # again: the ticket of an earlier run that this one repeats.
      def initialize(scheduler, passable = false, again = nil)
        @scheduler = scheduler
        @passable = passable
        @again = !again.nil?
        # Its caller is already here to wait, and has waited since then.
        @claimed = @again
        @enqueued_at = again&.enqueued_at || Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
        @wait_ms = 0.0
      end

      # Waits for a slot, yields its group, then frees it. Raises Cancelled when
      # cancelled? turns true before a slot is assigned. on_position receives
      # the number of requests ahead (0 when next) whenever it changes.
      # choose, when given, receives [[group, busy slots], ...] for the
      # groups with a free slot and returns one of those groups, or nil to
      # keep waiting (none of them can serve the request yet).
      def run(cancelled: nil, on_position: nil, choose: nil, &work) = @scheduler.run(self, cancelled, on_position, choose, &work)

      # Gives up a ticket that will never run, such as after a failed response.
      def cancel = @scheduler.cancel(self)
    end

    # Reserves a place in line, or raises Full.
    def enqueue(passable: false)
      @lock.synchronize do
        raise Closed, 'the server is shutting down' if @closed
        # A free slot with nobody ahead means the request starts at once.
        raise Unavailable, 'no GPU is available' if @disabled.all?
        raise Full, 'request queue is full' if @waiting.size >= free_slots + @depth
        ticket = Ticket.new(self, passable)
        change { @waiting << ticket }
        ticket
      end
    end

    # A place at the front of the line for a request that was accepted and
    # ran, and has to run again: ahead of every request that has not started,
    # behind others that run again, and whatever the depth. ticket: the one it
    # ran with; its wait goes on, so wait_ms covers the lost run too.
    def requeue(ticket)
      @lock.synchronize do
        raise Closed, 'the server is shutting down' if @closed
        raise Unavailable, 'no GPU is available' if @disabled.all?
        # Passable: it may wait for one GPU while another has a slot free.
        front = Ticket.new(self, true, ticket)
        change { @waiting.insert(@waiting.index { |other| !other.again } || @waiting.size, front) }
        # Those behind it see their new place.
        @changed.broadcast
        front
      end
    end

    def busy? = @lock.synchronize { @free.sum < @slots }
    # Slots in use, in all groups or in one.
    def active(group = nil) = @lock.synchronize { group ? @groups[group] - @free[group] : @slots - @free.sum }

    # Requests that wait: those in line, less the ones that can start now. One
    # that turned down the free slots waits (for a GPU that still loads, or a
    # looped place), and so do those that may not pass it.
    def queued = @lock.synchronize { waiting }

    # Seconds until a slot is free for one more request, roughly: the line
    # ahead of it at the pace that slots were freed lately. nil before any
    # request has finished.
    def estimate(ahead = nil)
      @lock.synchronize do
        slots = @groups.each_index.sum { |g| @disabled[g] ? 0 : @groups[g] }
        (ahead || @waiting.size) * @hold_ms / 1000 / slots if @hold_ms && slots.positive?
      end
    end

    # Wait until no request holds a slot of group. False if the block, asked
    # now and then, says to give up first.
    def wait_idle(group)
      @lock.synchronize do
        until @free[group] == @groups[group]
          return false if yield
          @changed.wait(@lock, @poll)
        end
      end
      true
    end

    # Take a group out of service, such as a replica that failed to load.
    # Requests there keep their slots until they end.
    def disable(group)
      @lock.synchronize do
        change { @disabled[group] = true }
        @changed.broadcast
      end
    end

    # Put a group back in service.
    def enable(group)
      @lock.synchronize do
        change { @disabled[group] = false }
        reconsider
      end
    end

    # Wake waiting requests to choose again, such as when a replica is ready.
    def changed = @lock.synchronize { reconsider }

    # Requests ahead of the ticket, or nil once it has left the line.
    def position(ticket) = @lock.synchronize { @waiting.index(ticket) }

    def cancel(ticket)
      @lock.synchronize do
        @changed.broadcast if change { @waiting.delete(ticket) }
      end
    end

    def run(ticket, cancelled, on_position, choose = nil)
      group = acquire(ticket, cancelled, on_position, choose)
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
      begin
        yield group
      ensure
        held = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - started
        @lock.synchronize do
          @hold_ms = @hold_ms ? 0.9*@hold_ms + 0.1*held : held
          change { @free[group] += 1 }
          reconsider
        end
      end
    end

    private

    # Count the time up to a change of the slots or the line, then make it.
    def change
      count_time
      yield.tap { @queue_peak = [@queue_peak, waiting].max }
    end

    # The slots and the line were as they are since the last call.
    def count_time
      now = @clock.call
      seconds, @counted_at = now-@counted_at, now
      return unless seconds.positive?
      @groups.each_with_index do |slots, g|
        busy = slots-@free[g]
        @slot_seconds[g] += (@disabled[g] ? busy : slots)*seconds
        @busy_seconds[g] += busy*seconds
        @full_seconds[g] += seconds if @free[g].zero?
      end
      @all_full_seconds += seconds if free_slots.zero? && !@disabled.all?
      @queue_seconds += waiting*seconds
    end

    # See #queued.
    def waiting
      return 0 if @waiting.empty?
      free, blocked = free_slots, false
      @waiting.count do |ticket|
        blocked ||= ticket.held && !ticket.passable
        blocked || ticket.held || (free -= 1).negative?
      end
    end

    def free_slots = @free.each_index.sum { |g| @disabled[g] ? 0 : @free[g] }

    # Every request that turned down the free slots looks at them again, in
    # line order, before those behind it may.
    def reconsider
      @waiting.each { |ticket| ticket.declined = false }
      @changed.broadcast
    end

    # Whether everyone ahead of the ticket at index lets it pass.
    def turn?(index) = @waiting.first(index).all? { |ticket| ticket.passable && ticket.declined }

    # The group the head of the line takes, or nil while none will do.
    def pick(choose)
      open = @free.each_index.select { |g| !@disabled[g] && @free[g].positive? }
      return if open.empty?
      return open.first unless choose
      group = choose.call(open.map { |g| [g, @groups[g]-@free[g]] })
      raise ArgumentError, "chose group #{group.inspect} without a free slot" unless group.nil? || open.include?(group)
      group
    end

    def acquire(ticket, cancelled, on_position, choose)
      reported = nil
      @lock.synchronize { ticket.claimed = true }
      loop do
        ahead = nil
        @lock.synchronize do
          drop_unclaimed
          ahead = @waiting.index(ticket)
          raise Closed, 'the server is shutting down' if @closed
          raise Cancelled, 'request was withdrawn from the queue' unless ahead
          raise Unavailable, 'no GPU is available' if @disabled.all?
          if turn?(ahead) && (group = pick(choose))
            change do
              @waiting.delete_at(ahead)
              @free[group] -= 1
            end
            ticket.wait_ms = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - ticket.enqueued_at
            @changed.broadcast
            return group
          end
          if turn?(ahead) && free_slots.positive?
            change { ticket.held = true } unless ticket.held
            if ticket.passable && !ticket.declined
              ticket.declined = true
              @changed.broadcast
            end
          end
        end
        # Callbacks run outside the lock: they may write to a slow socket.
        if ahead != reported
          on_position&.call(ahead)
          reported = ahead
        end
        if cancelled&.call
          cancel(ticket)
          raise Cancelled, 'client disconnected while queued'
        end
        @lock.synchronize do
          # Recheck under the lock so a wakeup between checks is not lost.
          # A head that its chooser turned down waits for the next change.
          next if @waiting.index(ticket) != ahead || (turn?(ahead) && !choose && free_slots.positive?)
          @changed.wait(@lock, @poll)
        end
      end
    rescue StandardError, Interrupt
      cancel(ticket)
      raise
    end

    def drop_unclaimed
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
      late = @waiting.select { |t| !t.claimed && now - t.enqueued_at > @claim_timeout }
      change { @waiting -= late } unless late.empty?
    end
  end
end
