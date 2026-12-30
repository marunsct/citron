module Citron
  # What became of one request's drafted tokens: by the drafter's confidence
  # in each (eight bins), its place in the block and whether it was reasoning;
  # and of the tokens copied from the conversation (CopyDraft).
  class DraftTally
    BINS = 8
    # [bin, position, phase, outcome] => tokens. Only judged tokens count: one
    # after a rejected token was never compared with the target.
    attr_reader :counts, :copied, :copies_accepted

    def self.bin(confidence) = [(confidence*BINS).to_i, BINS-1].min

    def initialize
      @counts = Hash.new(0)
      @copied = @copies_accepted = 0
    end

    # trace: [confidence, reasoning?] of each token of a block, of which the
    # first size were verified and the first accepted kept.
    def judge(trace, size, accepted)
      trace.first([accepted+1, size].min).each_with_index do |(confidence, reasoning), i|
        @counts[[DraftTally.bin(confidence), i+1, reasoning ? 'reasoning' : 'answer', i < accepted ? 'accepted' : 'rejected']] += 1
      end
    end

    def copy(size, accepted)
      @copied += size
      @copies_accepted += accepted
    end

    def empty? = @counts.empty? && @copied.zero?

    # For the request log: [judged, accepted] of the first token of a block,
    # the second and so on.
    def by_position
      return if @counts.empty?
      totals = Array.new(@counts.keys.map { |key| key[1] }.max) { [0, 0] }
      @counts.each do |(_, position, _, outcome), n|
        totals[position-1][0] += n
        totals[position-1][1] += n if outcome == 'accepted'
      end
      totals
    end
  end
end
