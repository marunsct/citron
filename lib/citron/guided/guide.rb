require_relative '../native'
require_relative 'tool_call'

module Citron
  module Guided
    # The bytes of each token, looked up once.
    class Pieces
      def initialize(vocab) = (@vocab, @bytes = vocab, {})

      # nil for control tokens and ids the vocabulary does not have (a model
      # may have spare output rows).
      def [](id)
        @bytes.fetch(id) do
          text = begin
            Vocab.piece(@vocab, id).b.freeze
          rescue RangeError
            nil
          end
          @bytes[id] = text unless text&.empty?
        end
      end

      # The first token of text that is not to be read as a tag.
      def first(text) = Vocab.tokens(@vocab, text.dup.force_encoding(Encoding::UTF_8), false, false).first
    end

    # What happened while one reply was held to its format. Sampling states
    # come and go; this belongs to the request.
    class Report
      # The reason no reply in the format could be finished, if so.
      attr_accessor :failed

      def initialize = reset
      # A request that runs again starts over.
      def reset = (@forced, @relaxed, @failed = {}, {}, nil)
      # Counted by place in the reply, so asking twice counts once.
      def force(at) = @forced[at] = true
      def relax(at) = @relaxed[at] = true
      def forced = @forced.size
      def fallbacks = @relaxed.size + (@failed ? 1 : 0)
      def relaxed? = !@relaxed.empty?
    end

    # What a request asks for.
    #   pieces         Pieces of the vocabulary
    #   ends           ids that end a reply, the usual one first
    #   call_start, call_end   ids of <tool_call> and </tool_call>
    #   answer         the Acceptor of an answer in text, nil where it is free
    #   call           the Acceptor of a call's body, nil if none may be made
    #   relax          whether the model goes on unguided where none of its
    #                  candidates fits, rather than the reply failing
    #   report         a Report
    Plan = Struct.new(:pieces, :ends, :call_start, :call_end, :answer, :call, :relax, :report, keyword_init: true) do
      def ends?(id) = (@ending ||= ends.to_h { |end_id| [end_id, true] }).key?(id)
    end

    # Where a reply stands in its format: an immutable state, one per token
    # that moves it, held by the Sampling that uses it. It only sees the
    # candidates the GPU returned (the 64 likeliest tokens): where none fits,
    # what must come next is written if it is certain, or if only the order of
    # the properties or the end of a list is open (Terminal#lead). Where the
    # model would have to choose a value, the reply fails or goes on unguided
    # (Plan#relax).
    #
    # Nothing here may raise into a decode step, which other requests share:
    # a failed reply is ended with an end token and reported in Report#failed.
    class Guide
      def self.start(plan) = new(plan, plan.answer, opens: !plan.call.nil?)

      # acceptor: nil while the text is free. call: inside a call. opens:
      # whether <tool_call> may come now. at: tokens guided so far.
      def initialize(plan, acceptor, call: false, opens: false, at: 0)
        @plan, @acceptor, @call, @opens, @at = plan, acceptor, call, opens, at
      end

      # Nothing to hold to until a call opens.
      def free? = @acceptor.nil?

      # The first count of pairs [id, value] whose token may come next.
      def legal(pairs, count)
        kept = []
        pairs.each do |pair|
          next unless legal?(pair[0])
          kept << pair
          break if kept.size == count
        end
        kept
      rescue StandardError => e
        broken(e)
        []
      end

      # The pairs to sample from: those of #legal, or if there are none, one
      # for what must come next, or all of them.
      def choose(pairs, count)
        kept = legal(pairs, count)
        return kept unless kept.empty?
        if !@plan.report.failed && (id = certain)
          @plan.report.force(@at)
        elsif @plan.relax && !@plan.report.failed
          @plan.report.relax(@at)
          return pairs
        else
          @plan.report.failed ||= "none of the likeliest tokens fits the format at token #{@at+1} of the answer, where only these may come: #{@acceptor.next_bytes}"
          id = @plan.ends.first
        end
        [[id, 0.0]]
      rescue StandardError => e
        broken(e)
        [[@plan.ends.first, 0.0]]
      end

      # The state after token id; nil once nothing is held to any more: the
      # reply is over, or it left the format (Plan#relax).
      def after(id)
        if free?
          return self unless id == @plan.call_start && @plan.call
          return Guide.new(@plan, @plan.call, call: true, at: @at+1)
        end
        return if !@call && @plan.ends?(id)
        return Guide.new(@plan, @plan.call, call: true, at: @at+1) if @opens && id == @plan.call_start
        if @call && id == @plan.call_end
          return unless @acceptor.complete?
          # After a call only another one, or the end, where the answer has a
          # format; otherwise the text is free again.
          return Guide.new(@plan, @plan.answer && AFTER_CALL, opens: true, at: @at+1)
        end
        bytes = @plan.pieces[id] or return
        acceptor = @acceptor.take(id, bytes) or return
        opens = @opens && bytes.match?(/\A\s*\z/n)
        return self if acceptor.equal?(@acceptor) && opens == @opens
        Guide.new(@plan, acceptor, call: @call, opens: opens, at: @at+1)
      rescue StandardError => e
        broken(e)
        nil
      end

      AFTER_CALL = Acceptor.of(Json::BLANK)

      private

      def legal?(id)
        return !@call && @acceptor.complete? if @plan.ends?(id)
        return @opens if id == @plan.call_start && @plan.call && !@call
        return @acceptor.complete? if @call && id == @plan.call_end
        bytes = @plan.pieces[id]
        !!(bytes && @acceptor.take(id, bytes))
      end

      # The token to go on with whatever the model prefers, or nil.
      def certain
        return @call ? @plan.call_end : @plan.ends.first if @acceptor.complete?
        [@acceptor.forced, @acceptor.lead].compact.reject(&:empty?).sort_by { |text| -text.bytesize }.each do |text|
          id = @plan.pieces.first(text)
          return id if id && legal?(id)
        end
        nil
      end

      def broken(error)
        @plan.report.failed ||= "#{error.class}: #{error.message}"
      end
    end
  end
end
