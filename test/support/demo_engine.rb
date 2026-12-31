require_relative 'fake_engine'
require_relative '../../lib/citron/cache_stats'
require_relative '../../lib/citron/profile'

# A FakeEngine that takes about as long as a card would, keeps a conversation
# in each slot and lets decoding requests share steps, so that a server with it
# shows real waits, stalls and cache misses. Its replies mean nothing.
class DemoEngine < FakeEngine
  Resident = Citron::PromptCache::Resident
  Held = Struct.new(:key, :size, :busy, :used)
  # What the next request of a key is to run into: the cause of a miss, its
  # part of the prompt and how much of the history is lost, 0 to 1.
  Miss = Struct.new(:cause, :reason, :part, :share)

  PREFILL_PER_SECOND = 4400.0
  CHUNK = 8192

  class << self
    # Miss by key, taken once; tokens that a key's reply has; conversations
    # that are parked, by key, for every engine to find.
    def misses = @misses ||= {}
    def lengths = @lengths ||= {}
    def parked = @parked ||= {}
  end

  # What every use of the GPU raises, or nil.
  attr_reader :broken
  # Seconds that loading the model takes.
  attr_accessor :load_seconds

  def initialize(...)
    super
    @held = Array.new(slots)
    @rows = 0
    @step = -> { step }
  end

  def load
    sleep(@load_seconds.to_f)
    raise @broken if @broken
  end

  def prepare(*) = @broken && raise(@broken)

  # As PromptCache after a failure: what was in the slots is gone.
  def broken=(error)
    @broken = error
    @held = Array.new(@slots) if error
  end
  def residents = @held.each_with_index.filter_map { |held, slot| Resident.new(slot, held.key, held.size, [], held.busy, nil) if held }

  def move_out(slot, key, size)
    DemoEngine.parked[key] = size
    @held[slot] = nil
    @moved << [slot, key, size]
    true
  end

  def unload
    @held.compact.each { |held| DemoEngine.parked[held.key] = held.size }
    @held = Array.new(@slots)
    [DemoEngine.parked.size, 0]
  end

  def generate(ids, limit, key: nil, timings: nil, pause: nil, **)
    key ||= 'none'
    slot = slot_for(key)
    timings.slot = slot
    outcome, kept = serve(key, ids.size, slot, timings)
    @held[slot] = Held.new(key, ids.size, true, clock)
    timings.cache_outcome = outcome
    read(ids.size-kept, kept, timings, pause)
    length = [DemoEngine.lengths.delete(key) || 200, limit].min
    length.times do |i|
      if i.positive?
        @rows += 1
        pause.call(@step)
        raise @broken if @broken
        timings.record_batched
      end
      yield i == length/2 ? ServerRig::TAGS['</think>'] : 1000+i%500
    end
    @held[slot]&.size = ids.size+length
  ensure
    @held[slot]&.busy = false if slot
  end

  private

  def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

  def slot_for(key)
    idle = (0...@slots).reject { |s| @held[s]&.busy }
    idle.find { |s| @held[s]&.key == key } || idle.find { |s| @held[s].nil? } || idle.min_by { |s| @held[s].used }
  end

  # Where the history comes from: [Outcome, tokens it serves].
  def serve(key, size, slot, timings)
    resident = @held[slot]
    path = 'live' if resident&.key == key
    history = path ? resident.size : DemoEngine.parked.delete(key)
    path ||= 'parked' if history
    DemoEngine.parked[resident.key] = resident.size if resident && resident.key != key
    miss = DemoEngine.misses.delete(key) if history
    history = [history, size-1].min if history
    kept = history.to_i
    kept = (kept*(1-miss.share)).to_i/2048*2048 if miss
    timings.setup_bytes = path == 'parked' ? kept*17_000 : 0
    Citron::Profile.time('turn/select session') { sleep(path == 'parked' ? 0.05+kept/250_000.0 : 0.004) }
    path = nil if kept.zero?
    outcome = Citron::CacheStats::Outcome.new(path || 'none', miss ? miss.reason : history ? 'hit' : 'key_not_found')
    outcome.cause, outcome.lost, outcome.history = miss ? miss.cause : history ? 'none' : 'new_key', history.to_i-kept, history
    outcome.part, outcome.diverged_at, outcome.restored_at = miss.part, kept+777, kept if miss&.part
    [outcome, kept]
  end

  def read(fresh, kept, timings, pause)
    timings.start_prompt(fresh, kept)
    (0...fresh).step(CHUNK) do |from|
      n = [CHUNK, fresh-from].min
      Citron::Profile.time('turn/prefill') { sleep(0.03 + n/PREFILL_PER_SECOND) }
      raise @broken if @broken
      timings.advance_prompt(n)
      pause.call if from+CHUNK < fresh
    end
    timings.finish_prompt
  end

  def step
    rows, @rows = @rows, 0
    Citron::Profile.time(rows > 1 ? "step/rows #{rows}" : 'step/alone') { sleep(0.0082 + 0.0008*rows) }
  end
end
