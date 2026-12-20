require_relative 'generation'
require_relative 'muse_glimmer_graph'

module Citron
  module MuseGlimmer
    # One Muse Glimmer sequence on resident GPU graphs: batched prefill
    # (with tail schedules) and greedy decode. Each #generate starts the
    # sequence over at position 0; there is no prompt cache yet.
    class Session
      attr_reader :spec, :capacity, :batch

      def self.open(path, capacity:, batch: 512, gpu_index: nil)
        model = GGUF.new(path)
        spec = Spec.new(model)
        problems = spec.problems
        raise ArgumentError, problems.join("\n") unless problems.empty?
        spec.install_layout!
        graphs = MuseGlimmer.graphs(model, spec, capacity, greedy: true, batch: batch)
        embedding = Weights::MappedRows.new(model.path, model.tensors.fetch('token_embd.weight'))
        begin
          Generation.send(:with_groups, graphs, gpu_index) do |active|
            yield new(spec, capacity, batch, active, embedding)
          end
        ensure
          embedding.close
        end
      end

      def initialize(spec, capacity, batch, active, embedding)
        @spec, @capacity, @batch, @active, @embedding = spec, capacity, batch, active, embedding
        @chain = active.map { |_, ctx, _| ctx }
        @widths = batch > 1 ? [[batch, 1]] + active.first[0].tail_modes : []
      end

      # Runs the prompt, then yields each greedy token id until the block
      # returns :stop, `limit` tokens or the context is full. Returns the
      # prompt seconds.
      def generate(ids, limit)
        raise ArgumentError, 'empty prompt' if ids.empty?
        raise ArgumentError, "prompt of #{ids.size} tokens does not fit the #{@capacity}-token context" if ids.size >= @capacity
        started = clock
        @pos = 0
        prefill(ids, ids.size - 1)
        step(ids.last, true)
        prompt_seconds = clock - started
        limit = [limit, @capacity - ids.size].min
        head = @active.last
        limit.times do |n|
          id = head[2][head[0].output*4, 4].unpack1('L<')
          break if yield(id) == :stop
          step(id, true) if n < limit - 1
        end
        prompt_seconds
      end

      private

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

      def prefill(ids, count)
        @widths.each do |width, mode|
          while @pos + width <= count
            first = @active.first
            @embedding.gather(ids.slice(@pos, width)) { |bytes| first[2].pointer(first[0].input*4, bytes) }
            positions = (@pos...@pos+width).to_a.pack('L<*')
            @active[0...-1].each { |g, _, arena| arena[g.position*4, positions.bytesize] = positions }
            Compute.check(Compute.run_chain(@chain, @active.size-1, mode))
            @pos += width
          end
        end
        ids[@pos...count].each { |id| step(id, false) }
      end

      def step(id, logits)
        first = @active.first
        @embedding.gather([id]) { |bytes| first[2].pointer(first[0].input*4, bytes) }
        position = [@pos].pack('L<')
        @active.each { |g, _, arena| arena[g.position*4, 4] = position }
        Compute.check(Compute.run_chain(@chain, logits ? @active.size : @active.size-1, 0))
        @pos += 1
      end
    end
  end
end
