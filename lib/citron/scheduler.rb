module Citron
  # Hands the GPU slots to requests in arrival order. A request takes a ticket
  # as soon as it is accepted, so a full queue can be refused before any
  # response has started, and then waits until it is first in line and a slot
  # is free. Each waiting request polls its own cancellation check, so a client
  # that disconnects while queued gives up its place without using the GPU.
  class Scheduler
    class Full < StandardError; end
    class Cancelled < StandardError; end
    # The server is shutting down (#close): no request starts any more.
    class Closed < Full; end

    # depth counts the requests that may wait while every slot is busy.
    # A ticket whose request never starts waiting (its response was dropped
    # before the body ran) loses its place after claim_timeout seconds.
    def initialize(slots: 1, depth: 8, poll: 0.25, claim_timeout: 10)
      raise ArgumentError, 'slots must be positive' unless slots.positive?
      raise ArgumentError, 'queue depth must be nonnegative' if depth.negative?
      @slots, @depth, @poll, @claim_timeout = slots, depth, poll, claim_timeout*1000.0
      @free = (0...slots).to_a
      @waiting = []
      @lock = Mutex.new
      @changed = ConditionVariable.new
      @closed = false
    end

    # Refuse new requests and send the waiting ones away with Closed;
    # requests that hold a slot keep it until they finish.
    def close
      @lock.synchronize do
        @closed = true
        @waiting.clear
        @changed.broadcast
      end
    end

    def closed? = @closed

    attr_reader :slots, :depth

    class Ticket
      attr_reader :enqueued_at
      attr_accessor :wait_ms, :claimed

      def initialize(scheduler)
        @scheduler = scheduler
        @enqueued_at = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
        @wait_ms = 0.0
      end

      # Waits for a slot, yields its index, then frees it. Raises Cancelled when
      # cancelled? turns true before a slot is assigned. on_position receives
      # the number of requests ahead (0 when next) whenever it changes.
      def run(cancelled: nil, on_position: nil, &work) = @scheduler.run(self, cancelled, on_position, &work)

      # Gives up a ticket that will never run, such as after a failed response.
      def cancel = @scheduler.cancel(self)
    end

    # Reserves a place in line, or raises Full.
    def enqueue
      @lock.synchronize do
        raise Closed, 'the server is shutting down' if @closed
        # A free slot with nobody ahead means the request starts at once.
        raise Full, 'request queue is full' if @waiting.size >= @free.size + @depth
        ticket = Ticket.new(self)
        @waiting << ticket
        ticket
      end
    end

    def busy? = @lock.synchronize { @free.size < @slots }
    def active = @lock.synchronize { @slots - @free.size }
    def queued = @lock.synchronize { [@waiting.size - @free.size, 0].max }

    # Requests ahead of the ticket, or nil once it has left the line.
    def position(ticket) = @lock.synchronize { @waiting.index(ticket) }

    def cancel(ticket)
      @lock.synchronize do
        @changed.broadcast if @waiting.delete(ticket)
      end
    end

    def run(ticket, cancelled, on_position)
      slot = acquire(ticket, cancelled, on_position)
      begin
        yield slot
      ensure
        @lock.synchronize do
          @free << slot
          @changed.broadcast
        end
      end
    end

    private

    def acquire(ticket, cancelled, on_position)
      reported = nil
      @lock.synchronize { ticket.claimed = true }
      loop do
        ahead = nil
        @lock.synchronize do
          drop_unclaimed
          ahead = @waiting.index(ticket)
          raise Closed, 'the server is shutting down' if @closed
          raise Cancelled, 'request was withdrawn from the queue' unless ahead
          if ahead.zero? && !@free.empty?
            @waiting.shift
            ticket.wait_ms = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - ticket.enqueued_at
            @changed.broadcast
            return @free.shift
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
          next if @waiting.index(ticket) != ahead || (ahead.zero? && !@free.empty?)
          @changed.wait(@lock, @poll)
        end
      end
    rescue StandardError, Interrupt
      cancel(ticket)
      raise
    end

    def drop_unclaimed
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
      @waiting.reject! { |t| !t.claimed && now - t.enqueued_at > @claim_timeout }
    end
  end
end
