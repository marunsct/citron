require 'minitest/mock'
require_relative '../../lib/citron/prompt_cache'

# A prompt cache over a GPU that only remembers what it was given: attention
# rows by position and recurrent states by the tokens they were saved for. It
# raises when a restored state or restored rows do not belong to the tokens,
# or to as many passes, so a test that ends without an error also proves what
# the cache restored. A state is a string that is filled again when the cache
# recycles it, as the real one's are: one that somebody still needed no longer
# fits then.
module FakeGpu
  Region = Struct.new(:tokens, :rows, :loops)

  class Target
    # Tokens computed; those restored are not counted. chunks: where each
    # prefill began and ended.
    attr_reader :prefilled, :chunks
    attr_accessor :sampling

    # state, kv: bytes of one recurrent state, and of one token's rows.
    def initialize(slots, state: 16, kv: 8)
      @state, @kv = state, kv
      @prefilled, @chunks = 0, []
      @regions = Array.new(slots) { Region.new([], [], 1) }
    end

    def tokens = @regions[0].tokens
    def position = tokens.size
    def loops = @regions[0].loops
    def loops=(n)
      raise 'two looped sequences' if n > 1 && @regions.drop(1).any? { |region| region.loops > 1 }
      @regions[0].loops = n
    end
    def state_bytes(n = loops) = @state*n
    def kv_bytes(n) = @kv*n*loops
    def snapshot(into: nil) = [(into || [+'']).tap { |parts| parts[0].replace(stamp) }, nil]
    def stamp = "#{loops}:#{tokens.size}:#{tokens.hash}"
    def slot_tokens(region) = @regions[region].tokens
    def swap_slot(region) = (@regions[0], @regions[region] = @regions[region], @regions[0])
    # Slots step one at a time.
    def batch_widths = []

    def rewind(n, state)
      tokens.slice!(n..)
      raise "wrong checkpoint #{state.inspect} for #{stamp}" unless state ? state[0][0] == stamp : n.zero?
      raise 'wrong attention rows' unless @regions[0].rows.first(n) == tokens
    end

    def prefill(ids)
      n = position
      @prefilled += ids.size
      @chunks << [n, n+ids.size]
      feed(ids)
      yield n, ids.size
    end

    # The next token depends on the whole sequence and on the passes.
    def self.next_token(tokens, loops = 1) = [tokens, loops].hash % 1000
    def step(id)
      feed([id])
      [Target.next_token(tokens, loops), 1.0].pack('L<e')
    end

    def feed(ids)
      @regions[0].rows[position..] = ids
      tokens.concat(ids)
    end

    def transfer_kv(n, data, stored = nil)
      return data.push(loops, *@regions[0].rows.first(n)) unless stored
      raise 'rows of another kind' unless data.first == loops
      @regions[0].rows = data[1, n]
    end
  end

  # Host memory never binds here: only ram_mib does.
  def fake_cache(slots: 4, capacity: 200_000, sessions: 64, ram_mib: 1024, state: 16, kv: 8, target: Target, **options)
    make = -> { target.new(slots, state: state, kv: kv) }
    gpu = made = make.call
    cache = Citron::Weights.stub(:loop_adapter, nil) do
      Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: sessions, ram_mib: ram_mib, **options)
    end
    cache.send(:memory).instance_variable_set(:@meminfo, '/nonexistent')
    cache.send(:memory).define_singleton_method(:report) { |*| }
    # A cache that opens its graphs again, after a failure, gets a new one.
    open = ->(*, **, &ready) { ready.call(made || make.call).tap { made = nil } }
    Citron::Qwen4Verifier.stub(:open, open) { Citron::Vocab.stub(:eog?, false) { yield cache, gpu } }
  ensure
    cache&.close
  end

  # Prefill ids; how the cache served them.
  def warm(cache, ids, key = nil, **options)
    cache.generate(ids, 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: key, **options)
    cache.outcome
  end

  # n tokens that nothing else has.
  def text(n)
    @unique = (@unique || 0) + 1
    Array.new(n) { |i| @unique*1_000_000+i }
  end

  def pins(cache) = cache.instance_variable_get(:@pins)
  def pin_sizes(cache) = pins(cache).entries.map { |pin| pin.tokens.size }
  def parked(cache) = cache.instance_variable_get(:@parked)

  # Nothing in a slot or parked: whoever comes next reads it all.
  def forget(cache)
    cache.slots.times { |s| cache.activate(s); cache.send(:empty_slot) }
    parked(cache).clear
  end
end
