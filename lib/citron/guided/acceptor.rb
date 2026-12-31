module Citron
  # Holding a reply to a format while it is sampled: which bytes may follow
  # the ones written so far (Acceptor), for JSON of a schema (Schema) or a
  # tool call (ToolCall), and which tokens those allow (Guide).
  module Guided
    # What an acceptor still expects, first thing first: node, then rest
    # (nil: nothing more). Shared between states and never changed.
    class Cell
      attr_reader :node, :rest
      def initialize(node, rest) = (@node, @rest = node, rest)
      def self.chain(nodes, rest) = nodes.reverse.reduce(rest) { |tail, node| Cell.new(node, tail) }
    end

    # A node either reads bytes (a terminal) or stands for others (#expand
    # yields a Cell for each way to go on).
    class Terminal
      def terminal? = true
      # Whether it may end here without reading another byte.
      def done? = false
      # How to go on where the model proposes nothing that fits:
      # [rank, bytes, owner], the lowest rank first. Only what holds the values
      # together has one, such as a property's name or a closing bracket, so
      # that no value is ever made up. bytes nil: a way that exists but is
      # not taken like that. owner: the object that the property belongs to,
      # since the names of two (anyOf) are a choice between them. nil: only the
      # model can say what comes.
      def lead = nil
      # step(byte): what to expect after byte: another terminal, :end once
      # this one is complete, or nil if it takes no such byte.
    end

    # Fixed bytes, one object for each.
    class Literal < Terminal
      # rank, owner: see Terminal#lead.
      def self.of(bytes, rank = nil, owner = nil) = bytes.b.bytes.reverse.reduce(nil) { |tail, byte| new(byte, tail, rank, owner) }
      def initialize(byte, tail, rank, owner) = (@byte, @tail, @rank, @owner = byte, tail, rank, owner)
      def step(byte) = byte == @byte ? @tail || :end : nil
      def bytes = @byte.chr + (@tail ? @tail.bytes : '')
      def lead = @rank && [@rank, (bytes unless @rank == NEVER), @owner]
    end

    # The ranks of Terminal#lead, the first one taken first: what closes an
    # object, a list or a call, required properties, a comma, properties that
    # may be left out (these two kinds in the schema's order), and names that
    # only the model can choose.
    CLOSING = [0].freeze
    COMMA = [2].freeze
    NEVER = [4].freeze
    def self.required(place) = [1, place]
    def self.optional(place) = [3, place]

    # One state of a table; on fills in where bytes lead.
    class Machine < Terminal
      attr_accessor :lead
      def initialize(done: false) = (@next, @done = Array.new(256), done)
      def done? = @done
      def step(byte) = @next[byte]

      def on(bytes, to)
        (bytes.is_a?(String) ? bytes.bytes : bytes).each { |byte| @next[byte] = to }
        self
      end
    end

    class Choice
      def initialize(nodes) = @nodes = nodes
      def terminal? = false
      def expand(rest) = @nodes.each { |node| yield Cell.new(node, rest) }
    end

    # Every way to read the bytes so far, immutable. Several may be open at
    # once: a schema may allow two forms that start alike.
    class Acceptor
      def self.of(*nodes) = new(*expand([Cell.chain(nodes, nil)]))

      # The terminals that cells lead to, and whether everything expected may
      # already be over.
      def self.expand(cells)
        out, complete = [], false
        until cells.empty?
          cell = cells.pop
          next complete = true unless cell
          node = cell.node
          if node.terminal?
            next if out.any? { |other| other.equal?(cell) || (other.node.equal?(node) && other.rest.equal?(cell.rest)) }
            out << cell
            cells << cell.rest if node.done?
          else
            node.expand(cell.rest) { |option| cells << option }
          end
        end
        [out, complete]
      end

      attr_reader :cells

      def initialize(cells, complete)
        @cells, @complete = cells, complete
        # Tokens already tried here that are refused (false) or change nothing
        # (true), as most do inside a long string. Tokens that lead on are not
        # kept: a compiled schema outlives the requests that walk through it.
        @tokens = {}
      end

      def complete? = @complete

      # The state after bytes, self if they change nothing, or nil if they
      # may not follow.
      def advance(bytes)
        cells, complete = @cells, @complete
        bytes.each_byte do |byte|
          following = []
          cells.each do |cell|
            node = cell.node.step(byte) or next
            following << (node == :end ? cell.rest : node.equal?(cell.node) ? cell : Cell.new(node, cell.rest))
          end
          return if following.empty?
          cells, complete = Acceptor.expand(following)
        end
        same?(cells, complete) ? self : Acceptor.new(cells, complete)
      end

      # #advance for a token, given its bytes.
      def take(id, bytes)
        known = @tokens[id]
        return known ? self : nil unless known.nil?
        state = advance(bytes)
        @tokens[id] = !state.nil? if state.nil? || state.equal?(self)
        state
      end

      BLANKS = [9, 10, 13, 32].freeze

      # The bytes that must come next, up to the first real choice (at most
      # limit). Optional blanks are no choice.
      def forced(limit = 64)
        state, out = self, ''.b
        while out.bytesize < limit && !state.complete?
          steps = (0..255).filter_map { |byte| (after = state.advance(byte.chr)) && [byte, after] }
          solid = steps.reject { |byte, _| BLANKS.include?(byte) }
          steps = solid unless solid.empty?
          break unless steps.size == 1
          out << steps[0][0]
          state = steps[0][1]
        end
        out
      end

      # What to go on with where the model proposes nothing that fits, or nil
      # (Terminal#lead). What may also end here ends: a number is not made longer.
      def lead
        leads = @cells.reject { |cell| cell.node.done? }.map { |cell| cell.node.lead }
        return if leads.empty? || !leads.all?
        first = leads.min_by(&:first)
        first[1] if leads.filter_map(&:last).uniq(&:object_id).size <= 1
      end

      # The bytes that may come next, for a log: at most count of them.
      def next_bytes(count = 8)
        found = (0..255).lazy.select { |byte| !BLANKS.include?(byte) && advance(byte.chr) }.first(count + 1).map { |byte| byte.chr.inspect[1..-2] }
        found.size > count ? "#{found.first(count).join(' ')} ..." : found.join(' ')
      end

      private

      def same?(cells, complete)
        complete == @complete && cells.size == @cells.size &&
          cells.each_with_index.all? { |cell, i| cell.equal?(@cells[i]) || (cell.node.equal?(@cells[i].node) && cell.rest.equal?(@cells[i].rest)) }
      end
    end
  end
end
