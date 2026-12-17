require_relative 'profile'

module Citron
  # One copy of the model on one GPU: its prompt cache (resident slots and
  # parked sessions) and the thread that runs its requests on that GPU.
  # A server with several GPUs keeps one replica per GPU behind one endpoint.
  class Replica
    attr_reader :index, :gpu_index, :cache, :slot_scheduler, :error

    # state: :loading until #load finishes (or :ready when the graphs are
    # recorded lazily by the first request), :failed if loading raised.
    def initialize(index, cache, slot_scheduler, gpu_index: nil, state: :ready)
      @index, @cache, @slot_scheduler, @gpu_index, @state = index, cache, slot_scheduler, gpu_index, state
    end

    def state = @state
    def ready? = @state == :ready
    def failed? = @state == :failed
    def slots = @slot_scheduler.slots
    def label = @gpu_index ? "GPU #{@gpu_index}" : 'GPU'

    # Run a request on this replica's GPU thread (see SlotScheduler#run).
    def run(sampling, ids, work, &deliver)
      @slot_scheduler.run(@cache.configuration(sampling, ids), work, prepare: -> { @cache.prepare(sampling, ids) }, &deliver)
    end

    # Load the weights and record the graphs now, on the GPU thread, rather
    # than on the first request. Returns true when the replica is ready.
    def load
      started = Profile.clock
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { nil }, prepare: -> { @cache.load })
      @state = :ready
      warn format('citron %s: ready in %.1f s', label, (Profile.clock-started)/1000)
      true
    rescue StandardError => e
      @state, @error = :failed, e
      warn "citron #{label}: failed to load, serving without it: #{e.message}"
      false
    end

    def to_h = {gpu: @gpu_index, state: @state, slots: slots}

    def close
      @slot_scheduler.close
      @cache.close
    end
  end

  # Picks the replica for the request at the head of the queue, among the
  # replicas with a free slot. Only ready replicas qualify. The one with the
  # fewest requests in its slots wins; ties go to the replica listed first,
  # so --gpu should name the GPU on the fastest link first.
  class Router
    def initialize(replicas)
      @replicas = replicas
    end

    # free: [[replica index, busy slots], ...] as Scheduler passes them.
    def choose(free)
      candidates = free.select { |index, _| @replicas.fetch(index).ready? }
      candidates.min_by { |index, busy| [busy, index] }&.first
    end
  end
end
