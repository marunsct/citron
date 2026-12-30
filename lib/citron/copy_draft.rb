module Citron
  # Drafts the next tokens from the conversation itself. Agents repeat much of
  # what they read (a file they edit, a path, a command): where the last GRAM
  # tokens appeared before, the ones that followed them then are proposed now.
  # That takes no GPU time, and the target judges the proposals as it does the
  # drafter's, so what is generated stays the same.
  #
  # One per slot, kept while the slot's conversation grows or is cut back.
  class CopyDraft
    GRAM = 4
    # Tokens after the match worth a round of their own.
    SHORTEST = 4
    # How far back a match is measured, and the match lengths told apart.
    LONGEST = 32
    LENGTHS = [8, 16, LONGEST].freeze
    # Tokens indexed at most before one round (about 10 ms). A long new prompt
    # is caught up with over several.
    CHUNK = 16_384
    # Tokens a round is taken to give before any was measured, and how fast
    # that estimate moves: with each round, and back while it is not used.
    PRIOR = 4.0
    RATE = 0.25
    RECOVERY = 0.01

    def initialize
      @index, @tokens = {}, []
      reset
    end

    # Start a request on tokens, the slot's conversation as it is now. What a
    # new conversation shares with the last one stays indexed.
    def start(tokens)
      common = shared(tokens)
      if common < @tokens.size
        # Entries past the shared part are stale. A lookup would refuse most
        # of them; rebuilding is cheaper once they are many.
        @index.clear if (rebuild = common*2 < @tokens.size)
        @tokens = tokens.first(rebuild ? 0 : common)
      end
      reset
      self
    end

    # The tokens to propose after tokens and anchor, at most count, or nil.
    # What it depends on is all in the past, tokens and earlier verdicts, so
    # that sampling stays exact.
    def propose(tokens, anchor, count)
      follow(tokens)
      size = tokens.size
      return if size < GRAM-1
      a, b, c = tokens.last(GRAM-1)
      at = @index[key(a, b, c, anchor)]
      # Past the tokens (cut back since), or an entry of another sequence.
      return unless at && at < size && tokens[at-1] == anchor && tokens[at-2] == c && tokens[at-3] == b && tokens[at-4] == a
      @length = bucket(tokens, at)
      return if size-at < SHORTEST || @copies[@length] < @drafts
      ids = tokens[at, count]
      # Image tokens cannot be generated.
      ids unless ids.any?(&:negative?)
    end

    # The verdict on a round of copied tokens, or of the drafter's.
    def copied(accepted) = @copies[@length] += RATE*(accepted-@copies[@length])

    def drafted(accepted)
      @drafts += RATE*(accepted-@drafts)
      @copies.map! { |rate| rate + RECOVERY*(PRIOR-rate) }
    end

    private

    def reset
      @copies, @drafts = Array.new(LENGTHS.size, PRIOR), 0.0
    end

    # 14 bits apart, token ids of 18 bits stay within a small Integer. Two
    # grams with the same key only cost a match: #propose compares tokens.
    def key(a, b, c, d) = (a << 42) ^ (b << 28) ^ (c << 14) ^ d

    # Index the tokens added since the last round. A gram is entered once a
    # token follows it, so that the last one never finds itself.
    def follow(tokens)
      from = @tokens.size
      upto = [tokens.size, from+CHUNK].min
      return if upto <= from
      @tokens.concat(tokens[from...upto])
      ([from, GRAM].max...upto).each do |at|
        @index[key(tokens[at-4], tokens[at-3], tokens[at-2], tokens[at-1])] = at
      end
    end

    # How many leading tokens are those already indexed.
    def shared(tokens)
      most = [tokens.size, @tokens.size].min
      return most if tokens.first(most) == @tokens.first(most)
      (0...most).bsearch { |n| tokens[0..n] != @tokens[0..n] }
    end

    # Which of LENGTHS the match before at reaches: a long one is more likely
    # to go on.
    def bucket(tokens, at)
      last, n = tokens.size, GRAM
      n += 1 while n < LONGEST && at-1-n >= 0 && tokens[at-1-n] == tokens[last-n]
      LENGTHS.index { |length| n < length } || LENGTHS.size-1
    end
  end
end
