module Citron
  # Finds reasoning that repeats itself: the same GRAM tokens, TIMES times
  # among the last WINDOW. Looked for every EVERY tokens once the reasoning is
  # FROM tokens long, where a loop costs more than it could still give.
  module ThinkingLoop
    FROM = 3000
    EVERY = 256
    WINDOW = 1024
    GRAM = 20
    TIMES = 4

    def self.due?(count) = count >= FROM && (count % EVERY).zero?

    def self.in?(tokens)
      tokens.each_cons(GRAM).tally.any? { |_, times| times >= TIMES }
    end

    # The reasoning so far as an immutable list, for a Sampling state: drafted
    # tokens that are rejected leave the state before them as it was.
    class Trail
      attr_reader :count, :id, :before
      def self.start = new(0, nil, nil)
      def initialize(count, id, before) = (@count, @id, @before = count, id, before)
      # Only a window of tokens is ever read; older ones are cut off.
      def add(id) = Trail.new(@count+1, id, (@count+1) % WINDOW == 0 ? copy : self)

      def loop?
        ThinkingLoop.due?(@count) && ThinkingLoop.in?(last(WINDOW))
      end

      def last(n)
        ids, at = [], self
        while at&.id && ids.size < n
          ids << at.id
          at = at.before
        end
        ids.reverse
      end

      private

      # This list again, its last window of tokens only.
      def copy
        ids = last(WINDOW)
        first = @count - ids.size
        ids.each_with_index.reduce(Trail.new(first, nil, nil)) { |at, (id, i)| Trail.new(first+i+1, id, at) }
      end
    end
  end
end
