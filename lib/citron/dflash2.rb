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

      # causal: for sampled requests. The number of proposals verified may
      # then depend only on what precedes each one, or the kept tokens
      # would no longer follow the drafter's distribution: stop at the first
      # proposal that lowers the estimated rate instead of taking the best
      # prefix overall.
      def initialize(causal: false)
        @causal = causal
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
        @empty = @rest = 0
        @pause = REST
        @tokens = @seconds = 0.0
        @measured = 0
      end

      # Tokens committed per second of decoding with the drafter (rests
      # included), over the recent rounds; nil until MEASURED of them ran.
      MEASURED = 12
      def rate = @measured >= MEASURED && @seconds.positive? ? @tokens/@seconds : nil

      # A token decoded without the drafter, during a rest.
      def observe_plain(seconds) = measure(1,seconds)

      # A round of tokens copied from the conversation: it says nothing about
      # the drafter's confidence or the cost of drafting.
      def observe_copy(accepted,seconds) = measure(1+accepted,seconds)

      # After this many rounds in a row whose best choice was to verify no
      # proposal, the drafter is not paying for itself: decode REST tokens
      # without it, then try again, resting twice as long each time up to
      # MAX_REST until a round proposes something.
      EMPTY_ROUNDS = 4
      REST = 16
      MAX_REST = 128

      # True while the next token should be decoded without drafting; each
      # call counts one such token.
      def rest?
        return false if @rest.zero?
        @rest -= 1
        true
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
          count = if @causal
                    (0...confidences.size).find { |i| rates[i+1] < rates[i] } || confidences.size
                  else
                    rates.each_index.max_by { |i| rates[i] }
                  end
        end
        if count.zero? && @rounds >= 12
          if (@empty += 1) >= EMPTY_ROUNDS
            @rest, @empty = @pause, 0
            @pause = [2*@pause,MAX_REST].min
          end
        elsif count.positive?
          @empty, @pause = 0, REST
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
        measure(1+accepted,seconds)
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

      def measure(tokens,seconds)
        @tokens = 0.9*@tokens+tokens
        @seconds = 0.9*@seconds+seconds
        @measured += 1
      end

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || @unit*RELATIVE_COST.fetch(n)
    end

    # stop, when given, is asked before each round: if it returns true,
    # decoding pauses there with no verification or injection pending, and
    # the last element of the result is [anchor, sampling] to continue from
    # (the anchor already emitted; nil when decoding finished). Pass
    # emitted_anchor: true to continue from such an anchor.
    # tally: a DraftTally to count the verdicts in. copy: a CopyDraft that may
    # propose a round's tokens in the drafter's place (needs v.tokens).
    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive,
                    stop: nil, emitted_anchor: false, tally: nil, copy: nil)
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
        # A forced token is the drafter path's to write; the copies know none.
        copies = copy.propose(v.tokens,anchor,width-1) if copy && pos+width<=capacity && !sampling.forcing
        if copies.nil? && (pos+width>capacity || adaptive&.rest?)
          handle.flush_injection
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1)
          adaptive&.observe_plain(Process.clock_gettime(Process::CLOCK_MONOTONIC)-t)
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        if copies
          # Verification overwrites the features that a deferred injection
          # reads; a forecast would have consumed them.
          handle.flush_injection
          proposals = copies.map { |id| [id,{id=>1.0}] }
        else
          history = v.penalty_history if sampling.penalties? && v.respond_to?(:penalty_history)
          trace = [] if tally
          proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive,history:history,trace:trace)
        end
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
        adaptive&.public_send(copies ? :observe_copy : :observe,good,Process.clock_gettime(Process::CLOCK_MONOTONIC)-round_start)
        if copies
          tally&.copy(copies.size,good)
          copy.copied(good)
        else
          tally&.judge(trace,proposals.size,good)
          copy&.drafted(good)
        end
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
      end
      [rounds,emitted,proposed,accepted,elapsed,nil]
    end

    # history: the committed tokens before the anchor that the target's
    # penalties look at (nil without penalties). The drafter then proposes
    # from the distribution the target will judge with: the same penalties
    # on the recent tokens, then the request's top-k, top-p and min-p.
    # Verification is exact for any proposal distribution; a closer one is
    # accepted more often.
    # trace, when given, receives [confidence, reasoning?] for each proposal.
    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil,history:nil,trace:nil)
      propose_lattice(handle.lattice(pos,anchor),anchor,width,sampling,rng,min_confidence,adaptive,history:history,trace:trace)
    end

    # #propose from a forecast already run: raw holds at least width-1
    # lattice rows (DraftGraph#lattice or one of #lattice_segments).
    def self.propose_lattice(raw,anchor,width,sampling,rng,min_confidence,adaptive=nil,history:nil,trace:nil)
      raise ArgumentError, 'lattice too short for the width' if raw.bytesize < (width-1)*1088
      predecessor = 0
      proposals = []
      confidences = [] if adaptive
      recent = (history + [anchor]).last(Sampling::HISTORY) if history
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        logits = sampling.penalize(ids,logits,recent) if recent
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test, and in every
        # mode the untruncated one.
        temp = sampling.temperature
        q = sampling.proposal(ids,logits)
        # None of the candidates fits the reply's format (Sampling#steer).
        break unless q
        if adaptive || trace || min_confidence.positive?
          # A forced token (Sampling#steer) is certain to be accepted.
          confidence = sampling.forcing ? 1.0 : Sampling.distribution(ids,logits,temp.zero? ? 1.0 : temp).values.max
          break if !adaptive && confidence < min_confidence
          confidences << confidence if adaptive
          trace << [confidence,sampling.reasoning?] if trace
        end
        id = Sampling.draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
        # A forced token outside the drafter's candidates has no row of
        # logits to continue from.
        break unless predecessor
        sampling = sampling.after_token(id)
        recent = (recent + [id]).last(Sampling::HISTORY) if recent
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
