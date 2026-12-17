require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Citron
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs seeded from the 7900 XTX Q4 width replay, including
      # drafting. Width five interpolates its neighbors; all widths learn online.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      attr_reader :shortened, :lengthened

      def initialize
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            bin = bucket(p)
            survival *= (@hits[bin]+6*p)/(@seen[bin]+6)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def observe(accepted,seconds)
        n = @selected.size
        unit = seconds/RELATIVE_COST.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || @unit*RELATIVE_COST.fetch(n)
    end

    # stop, when given, is asked before each round: if it returns true,
    # decoding pauses there with no verification or injection pending, and
    # the last element of the result is [anchor, sampling] to continue from
    # (the anchor already emitted; nil when decoding finished). Pass
    # emitted_anchor: true to continue from such an anchor.
    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive,
                    stop: nil, emitted_anchor: false)
      rounds = emitted = proposed = accepted = 0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        emitted += 1
        emitted<limit
      end
      live = emitted_anchor ? limit.positive? : emit.call(anchor)
      while live
        if stop&.call
          handle.flush_injection
          v.flush_deferred
          return [rounds,emitted,proposed,accepted,elapsed,[anchor,sampling]]
        end
        sampling = sampling.after_token(anchor)
        pos = v.position
        if pos+width>capacity
          handle.flush_injection
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1)
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive)
        elapsed[:inject_and_draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor]+proposals.map(&:first)
        rows = v.verify(block,minimum_keep:1)
        good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng)
        elapsed[:verify] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        v.commit(1+good,defer:true)
        handle.inject(pos,1+good,defer:true)
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        adaptive.observe(good,Process.clock_gettime(Process::CLOCK_MONOTONIC)-round_start) if adaptive
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
      end
      [rounds,emitted,proposed,accepted,elapsed,nil]
    end

    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil)
      raw = handle.lattice(pos,anchor)
      predecessor = 0
      proposals = []
      confidences = [] if adaptive
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        temp = sampling.temperature
        q = Sampling.distribution(ids,logits,temp)
        if adaptive || min_confidence.positive?
          confidence = temp.zero? ? Sampling.distribution(ids,logits,1.0).values.max : q.values.max
          break if !adaptive && confidence < min_confidence
          confidences << confidence if adaptive
        end
        id = Sampling.draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
        sampling = sampling.after_token(id)
      end
      adaptive ? proposals.first(adaptive.choose(confidences,min_confidence)) : proposals
    end

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    # Advance the phase only along the accepted prefix. The next round consumes
    # the correction or bonus as its anchor, including when it closes thinking.
    def self.accept(proposals,rows,sampling,rng)
      proposals.each_with_index do |(id,q),i|
        p = sampling.target(rows[i])
        if rng.rand*q.fetch(id)<p.fetch(id,0.0)
          sampling = sampling.after_token(id)
          next
        end
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,Sampling.draw(residual,rng),sampling]
      end
      [proposals.size,sampling.sample(rows.last,rng),sampling]
    end
  end
end
