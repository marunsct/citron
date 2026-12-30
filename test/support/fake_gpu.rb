require 'minitest/mock'
require_relative '../../lib/citron/replica'

# Prompt caches over a GPU that only remembers what it was given: attention
# rows by position and recurrent states by the tokens they were saved for. It
# raises when a restored state or restored rows do not belong to the tokens,
# so a test that ends without an error also proves what the cache restored.
# A state is a string that is filled again when the cache recycles it, as the
# real one's are: one that somebody still needed no longer fits then.
module FakeGpu
  class Target
    # Tokens computed; those restored are not counted.
    attr_reader :prefilled
    attr_accessor :sampling
    # The tokens it predicts, one for each step.
    attr_accessor :script

    # state, kv: bytes of one recurrent state, and of one token's rows.
    def initialize(slots, state: 16, kv: 8)
      @state, @kv = state, kv
      @prefilled = 0
      @regions = Array.new(slots) { [[], []] }
    end

    def tokens = @regions[0][0]
    def position = tokens.size
    def state_bytes = @state
    def kv_bytes(n) = @kv*n
    def snapshot(into: nil) = [(into || [+'']).tap { |parts| parts[0].replace(stamp) }, nil]
    def stamp = FakeGpu.stamp(tokens)
    def slot_tokens(region) = @regions[region][0]
    def truncate_kv(kv, n) = kv.slice!(n..)
    def swap_slot(region) = (@regions[0], @regions[region] = @regions[region], @regions[0])

    # Slots step one at a time.
    def batch_widths = []

    def append_kv(from, to, kv)
      raise 'copy does not end at from' unless kv.size == from
      kv.concat(@regions[0][1][from...to])
    end

    def rewind(n, state)
      tokens.slice!(n..)
      raise "wrong checkpoint #{state.inspect} for #{stamp}" unless state ? state[0][0] == stamp : n.zero?
      raise 'wrong attention rows' unless @regions[0][1].first(n) == tokens
    end

    def prefill(ids)
      n = position
      @prefilled += ids.size
      @regions[0][1][n, ids.size] = ids
      tokens.concat(ids)
      yield n, ids.size
    end

    # One decode step: its candidates are the script's next token alone.
    def step(id)
      @regions[0][1][position] = id
      tokens << id
      [@script.shift, 1.0].pack('L<e')
    end

    def transfer_kv(n, data, stored = nil)
      stored ? @regions[0][1] = data.first(n) : data.concat(@regions[0][1].first(n))
    end
  end

  def self.stamp(tokens) = "#{tokens.size}:#{tokens.hash}"

  # Host memory never binds here: only ram_mib does.
  def fake_store(ram_mib: 40_960, **options) = Citron::SessionStore.new(ram_mib: ram_mib, meminfo: '/nonexistent', **options)

  # gpus caches that share store, each with its Target.
  def fake_caches(gpus: 1, slots: 4, store: fake_store, capacity: 200_000, sessions: 64, state: 16, kv: 8, target: Target, **options)
    targets = Array.new(gpus) { target.new(slots, state: state, kv: kv) }
    queue = targets.dup
    caches = Array.new(gpus) { Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: sessions, store: store, **options) }
    # A cache that opens its graphs again, after a failure, gets a new one.
    open = ->(*, **, &ready) { ready.call(queue.shift || target.new(slots, state: state, kv: kv)) }
    Citron::Qwen4Verifier.stub(:open, open) do
      caches.each { |cache| cache.prepare(nil, [0]) } # In order: cache i gets target i.
      yield caches, targets, store
    end
  ensure
    caches&.each(&:close)
    store.close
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
end
