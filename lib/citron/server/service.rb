require_relative '../compute'
require_relative '../devices'
require_relative '../replica'
require_relative '../scheduler'

module Citron
  class Server
    # Seconds between attempts to load a GPU that is out of service again, and
    # before the first one when no other GPU can serve.
    GPU_RETRY_SECONDS = 60
    GPU_RETRY_SOON = 5

    # Which GPUs serve: one that keeps failing goes out of service
    # (Replica#run) and comes back once it loads again. One that somebody
    # drained (Admin) stays out until they resume it.
    #
    # Locks, outermost first: @load_lock (one model loads at a time),
    # @service_lock (retries and what the queue knows of each GPU), then the
    # queue's own. Replica's lock is a leaf.
    module Service
      # Tell the queue whether replica serves, as it is now, and plan the next
      # attempt to load it if not. Called after its state may have changed;
      # of two calls at once the later one sees the final state.
      def settle(replica)
        service_lock.synchronize do
          if replica.failed?
            @scheduler.disable(replica.index)
            plan_retry(replica)
          else
            retries.delete(replica.index)
            replica.in_service? ? @scheduler.enable(replica.index) : @scheduler.disable(replica.index)
          end
        end
      end

      # GET /health: [HTTP status, body]. Only a server that cannot serve at
      # all is unhealthy; the body tells the rest.
      def health
        states = replicas.map(&:state)
        status = if @closing then 'stopping'
                 elsif states.include?(:ready)
                   if !(states & %i[failed draining drained]).empty? then 'degraded'
                   else states.include?(:loading) ? 'loading' : 'ok'
                   end
                 elsif states.include?(:loading) then 'loading'
                 # Nothing is wrong with the GPUs, but none may serve.
                 else states.include?(:failed) ? 'failed' : 'drained'
                 end
        gpus = replicas.map { |r| {gpu: r.gpu_index, state: r.state, error: (r.error&.message if r.failed?)}.compact }
        [%w[failed drained stopping].include?(status) ? 503 : 200, {status: status, gpus: gpus}]
      end

      private

      def service_lock = @service_lock ||= Mutex.new
      # Replica index => Retry.
      def retries = @retries ||= {}
      Retry = Struct.new(:at, :tries)

      # Under @service_lock.
      def plan_retry(replica)
        return retries.delete(replica.index) unless replica.retryable?
        return if @closing || !@gpu_retry&.positive?
        retries[replica.index] ||= Retry.new(monotonic + @gpu_retry, 0)
        # With no GPU left every request is refused: do not wait that long.
        if replicas.none?(&:in_service?)
          retries.each_value { |r| r.at = [r.at, monotonic + [GPU_RETRY_SOON * 2**[r.tries, 10].min, @gpu_retry].min].min }
        end
        @service_changed.broadcast
        @retrier ||= Thread.new { retry_failed }.tap { |thread| thread.name = 'citron-gpu-retry' }
      end

      # Load failed replicas again as they fall due, until the server closes.
      def retry_failed
        until @closing
          index = service_lock.synchronize do
            next if @closing
            index, due = retries.min_by { |_, r| r.at }
            wait = due.at - monotonic if due
            next index if wait && wait <= 0
            @service_changed.wait(service_lock, wait)
            nil
          end
          try_again(replicas[index]) if index
        end
      rescue StandardError => e
        warn "citron: no longer retrying failed GPUs: #{e.full_message}"
      end

      def try_again(replica)
        worth_it = begin
          @retry_check ? @retry_check.call(replica) : room?(replica)
        rescue StandardError => e
          warn "citron #{replica.label}: could not tell whether the model fits: #{e.message}"
          true
        end
        # One model loads at a time (Boot#load_replicas).
        load_lock.synchronize { replica.load unless @closing } if worth_it
        service_lock.synchronize do
          if (r = retries[replica.index])
            r.tries += 1
            r.at = monotonic + @gpu_retry
          end
        end
        settle(replica)
      end

      # Whether the memory plan fits the GPU, so that reading the weights again
      # may be worth it. Its budget counts what other programs hold, not what
      # is left here of the last attempt, which the next one frees first.
      # Unknown, or --no-vram-check: worth a try.
      def room?(replica)
        plan = @plan&.at(replica.index) or return true
        settings = @config&.fetch(:values) || {}
        return true if settings['vram-check'] == false
        device = Compute.devices.find { |d| d[:index] == plan[:gpu] } or return true
        plan[:total] + settings.fetch('vram-reserve', 0)*1024**2 <= (Devices.budget(device) || device[:heap])
      end

      def load_lock = @load_lock ||= Mutex.new

      # Wake the retries to see that the server closes.
      def stop_retrying = service_lock.synchronize { @service_changed&.broadcast }

      def monotonic = Process.clock_gettime(Process::CLOCK_MONOTONIC)

      def service_metrics
        out = +"# HELP citron_replica_state State of each GPU: 1 for the one it is in.\n# TYPE citron_replica_state gauge\n"
        replicas.each do |r|
          %i[loading ready failed draining drained].each { |state| out << %(citron_replica_state{gpu="#{gpu_name(r)}",state="#{state}"} #{r.state == state ? 1 : 0}\n) }
        end
        out << "# HELP citron_gpu_failures_total Times work on a GPU failed: a dispatch, or loading the model for a request.\n"
        out << "# TYPE citron_gpu_failures_total counter\n"
        replicas.each { |r| out << %(citron_gpu_failures_total{gpu="#{gpu_name(r)}"} #{r.failures}\n) }
        out
      end

      # The only GPU of a server without --gpu has no index.
      def gpu_name(replica) = replica.gpu_index || 'default'
    end
  end
end
