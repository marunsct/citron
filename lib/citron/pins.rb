module Citron
  # The openings that a prompt cache keeps for whatever conversation starts
  # with them (--pin-prefixes), such as a long system prompt and its tools:
  # which are worth a place, and which make way for others. PromptCache copies
  # their rows and states; here they are entries like the parked ones
  # (PromptCache::Parked), with one checkpoint, at their end. Nothing takes
  # them out to continue them: they are copied from.
  class Pins
    # A long opening takes one of limit places. Shorter ones are many and
    # cheap, so there are SHORT_PLACES times as many places for them.
    LONG = 8192
    SHORT_PLACES = 3
    # Openings remembered while they wait for a second conversation.
    SIGHTINGS = 1024

    # The least recently used comes first.
    attr_reader :entries

    def initialize(limit)
      @limit, @entries, @seen = limit, [], {}
    end

    def on? = @limit.positive?
    def bytes = @entries.sum(&:bytes)
    def clear = @entries.clear
    def holds?(tokens, layout) = @entries.any? { |pin| pin.layout == layout && pin.tokens == tokens }

    # The longest one that ids starts with, of at most max tokens.
    def longest(ids, max, layout)
      @entries.select { |pin| pin.layout == layout && pin.tokens.size <= max && ids.first(pin.tokens.size) == pin.tokens }
              .max_by { |pin| pin.tokens.size }
    end

    def used(pin) = @entries.push(@entries.delete_at(@entries.index { |entry| entry.equal?(pin) }))

    # A conversation started with tokens and goes on with rest. Whether
    # another one did too, so that the opening is worth a pin.
    #
    # For a long opening its key says which conversation it is: one that is
    # read again after a rewrite or an eviction is no second one. Without a
    # key, and for a short opening, which agents of one key may share, it is
    # what follows.
    def shared?(tokens, rest, layout, key = nil)
      return false if holds?(tokens, layout)
      seen = (@seen[[tokens.size, tokens.hash, layout]] ||= [])
      who = tokens.size >= LONG && key || rest.hash
      seen << who unless seen.include?(who)
      @seen.shift while @seen.size > SIGHTINGS
      seen.size > 1 && place?(tokens.size)
    end

    # Whether a pin of size tokens that no client asked for would stay. Those
    # that one asked for go last, but leave it a place, unless there is only one.
    def place?(size) = @limit > 1 || size < LONG || @entries.none? { |pin| pin.origin == :asked && long?(pin) }

    # A client asks for the pin that holds tokens. Whether there is one.
    def ask(tokens, layout)
      @entries.each { |pin| pin.origin = :asked if pin.layout == layout && pin.tokens == tokens }
      holds?(tokens, layout)
    end

    # Keep pin. Returns those that made way for it.
    def add(pin)
      @entries << pin
      @seen.delete([pin.tokens.size, pin.tokens.hash, pin.layout])
      long, short = @entries.partition { |entry| long?(entry) }
      gone = [[long, @limit], [short, @limit*SHORT_PLACES]].flat_map { |group, most| leaving(group, most).first([group.size-most, 0].max) }
      gone.each { |entry| remove(entry) }
    end

    # Drop the one that is worth least, for its memory.
    def shift = remove(leaving(@entries, @entries.size).first)

    private

    def long?(pin) = pin.tokens.size >= LONG

    def remove(pin)
      @entries.delete_if { |entry| entry.equal?(pin) }
      pin
    end

    # pins in the order in which they make way when most may stay: first those
    # inside a longer one, since who starts with all of the longer one needs
    # none of them, then the server's others, then those that clients asked
    # for. One place is never a client's to keep, unless it is the only one.
    def leaving(pins, most)
      kept = pins.select { |pin| pin.origin == :asked }.last([most-1, 1].max)
      own = pins.reject { |pin| kept.any? { |other| other.equal?(pin) } }
      own.partition { |pin| pins.any? { |longer| on_the_way?(pin, longer) } }.flatten(1) + kept
    end

    # Whether pin holds an earlier part of longer and was made there only
    # because two conversations passed that place. Where two parted, others will.
    def on_the_way?(pin, longer)
      size = pin.tokens.size
      pin.origin.nil? && long?(pin) && size < longer.tokens.size && pin.layout == longer.layout && longer.tokens.first(size) == pin.tokens
    end
  end
end
