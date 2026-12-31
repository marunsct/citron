module Citron
  # Finds reasoning that repeats itself: among the last WINDOW tokens, COVER
  # or more lie in runs of GRAM tokens that occur TIMES times without
  # overlapping. A rule of a table, a row of zeros or one long path named again
  # and again covers less. Looked for every EVERY tokens once the reasoning
  # is FROM tokens long, where a loop costs more than it could still give.
  module ThinkingLoop
    FROM = 3000
    EVERY = 256
    WINDOW = 1024
    GRAM = 20
    TIMES = 4
    COVER = 256

    def self.due?(count) = count >= FROM && (count % EVERY).zero?

    def self.in?(tokens)
      covered = Array.new(tokens.size)
      tokens.each_cons(GRAM).with_index.group_by(&:first).each_value do |found|
        next if found.size < TIMES
        starts = found.map(&:last)
        free = times = 0
        starts.each { |at| free, times = at+GRAM, times+1 if at >= free }
        starts.each { |at| covered.fill(true, at, GRAM) } if times >= TIMES
      end
      covered.count(true) >= COVER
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
