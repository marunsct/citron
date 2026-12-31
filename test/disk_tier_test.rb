require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'
require 'stringio'
require_relative '../lib/citron/prompt_cache'

# The disk tier (--cache-disk): the prompt cache written when a server
# stops and loaded on demand by the next one.
class DiskTierTest < Minitest::Test
  # Attention rows by position; recurrent state rewinds only to a checkpoint.
  class Target
    attr_reader :tokens
    attr_accessor :sampling
    def initialize = (@tokens, @rows = [], [])
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot(into: nil) = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      raise 'wrong rows' unless @rows.first(n) == @tokens.first(n)
      @tokens.slice!(n..)
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      stored_tokens ? @rows = data.first(n) : data.concat(@rows.first(n))
    end
  end

  class Timings
    attr_accessor :cache_outcome
    def start_prompt(*) = nil
    def advance_prompt(*) = nil
    def finish_prompt = nil
  end

  def setup = @dir = Dir.mktmpdir('citron-disk')
  def teardown = FileUtils.rm_rf(@dir)

  def disk(fingerprint: 'm1', max_mib: 64, ttl_hours: 24, clock: -> { Time.now.to_f })
    Citron::DiskTier.new(@dir, max_mib: max_mib, ttl_hours: ttl_hours, fingerprint: fingerprint, clock: clock)
  end

  # A server's cache with its own store, using disk.
  def with_cache(disk, pins: 0)
    cache = Citron::PromptCache.new(nil,nil,65536,sessions:4,pins:pins)
    cache.store.disk = disk
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key = nil)
    timings = Timings.new
    cache.generate(ids,0,sampling:Citron::Sampling.new,seed:1,reuse:true,key:key,timings:timings)
    [cache.cached_tokens, timings.cache_outcome]
  end

  def deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 30

  def test_conversations_evicted_from_ram_overflow_to_disk_while_running
    convos = Array.new(6) { |i| (i*100_000...i*100_000+3000).to_a }
    with_cache(disk) do |c|
      c.store.overflow = 1024**3
      # sessions: 4, one of them the live one: the oldest go out by count.
      convos.each_with_index { |ids, i| warm(c, ids, "K#{i}") }
      c.store.flush_overflow
      assert_operator c.store.stats.to_h[:disk_overflows], :>=, 2
      assert_equal 0, c.store.overflow_pending
      refute c.store.entries.any? { |e| e.key == 'K0' }
      n, o = warm(c, convos[0]+[1], 'K0')
      assert_equal [convos[0].size-1, 'disk'], [n, o.path]
    end
    # An hour's allowance smaller than a conversation writes none.
    FileUtils.rm_rf(Dir.glob(File.join(@dir, '*')))
    with_cache(disk) do |c|
      c.store.overflow = 1
      convos.each_with_index { |ids, i| warm(c, ids, "K#{i}") }
      c.store.flush_overflow
      assert_equal 0, c.store.stats.to_h[:disk_overflows].to_i
    end
    # Without overflow the evicted ones are gone.
    FileUtils.rm_rf(Dir.glob(File.join(@dir, '*')))
    with_cache(disk) do |c|
      convos.each_with_index { |ids, i| warm(c, ids, "K#{i}") }
      assert_equal 0, c.store.disk.size
      _, o = warm(c, convos[0]+[1], 'K0')
      assert_equal 'none', o.path
    end
  end

  def test_parked_and_resident_conversations_survive_a_restart
    a = (0...20000).to_a
    b = (100_000...103_000).to_a
    with_cache(disk) do |c|
      warm(c, a, 'A')
      warm(c, b, 'B') # parks A; B stays resident
      assert_equal 1, c.persist_residents(c.store.disk, deadline)
      assert_equal 1, c.store.persist(deadline)
    end
    restarted = disk
    assert_equal 2, restarted.size
    with_cache(restarted) do |c|
      n, o = warm(c, a+[1], 'A')
      assert_equal [a.size-1, 'disk', 'hit'], [n, o.path, o.reason]
      n, o = warm(c, b+[1,2], 'B')
      assert_equal [b.size-1, 'disk', 'hit'], [n, o.path, o.reason]
      # Each was claimed once: a third run would find them only if written again.
      assert_equal 0, c.store.disk.size
      assert_equal 2, c.store.stats.to_h[:disk_restores]
      # A divergence restores the checkpoint written with the entry.
      edit = a+[1,2]
      edit[19_000] = -1
      warm(c, (200_000...200_100).to_a, 'C')
      assert_equal 18_432, warm(c, edit, 'A')[0]
    end
  end

  def test_entries_expire_and_other_models_do_not_load_them
    now = 1_000_000.0
    d = disk(clock: -> { now })
    with_cache(d) do |c|
      warm(c, (0...5000).to_a, 'A')
      c.persist_residents(d, deadline)
    end
    assert_equal 1, disk(fingerprint: 'm1', clock: -> { now + 3600 }).size
    now += 25*3600
    assert_equal 0, disk(clock: -> { now }).size
    assert_empty Dir.children(@dir)

    with_cache(disk) do |c|
      warm(c, (0...5000).to_a, 'A')
      c.persist_residents(c.store.disk, deadline)
    end
    assert_equal 0, disk(fingerprint: 'other').size
    assert_empty Dir.children(@dir)
  end

  def test_size_cap_drops_the_oldest_and_a_branch_replaces_its_older_state
    t = 0.0
    d = disk(max_mib: 0.15, clock: -> { t += 1 })
    with_cache(d) do |c|
      %w[A B C].each_with_index do |key, i|
        warm(c, Array.new(12_000) { |j| i*100_000+j }, key)
        c.persist_residents(d, deadline)
      end
      # About 60 KB each, 150 KB in all: the oldest (A) went.
      assert_equal 2, d.size
      warm(c, Array.new(12_000) { |j| 200_000+j } + [5], 'C')
      c.persist_residents(d, deadline)
      assert_equal 2, d.size
    end
    with_cache(disk(max_mib: 0.15, clock: -> { 10.0 })) do |c|
      assert_equal 'key_not_found', warm(c, Array.new(12_000) { |j| j } + [1], 'A')[1].reason
      assert_equal 12_000, warm(c, Array.new(12_000) { |j| 200_000+j } + [5, 6], 'C')[0]
    end
  end

  def test_large_strings_are_written_beside_the_header_and_read_back
    big = Random.new(1).bytes(100_000)
    value = [[big, 'small'], [[big.reverse, 'h'], nil], nil, {8192 => [[big[0, 5000]], nil]}]
    blobs = []
    header = Citron::DiskTier::Blobs.cut(value, blobs)
    assert_equal [100_000, 100_000, 5000], blobs.map(&:bytesize)
    assert_operator Marshal.dump(header).bytesize, :<, 1000
    io = StringIO.new(blobs.join)
    assert_equal value, Citron::DiskTier::Blobs.paste(Marshal.load(Marshal.dump(header)), io)
  end

  # The next run must compute the same fingerprint (Array#hash would not).
  def test_the_fingerprint_is_the_same_in_another_process
    require_relative '../lib/citron/server'
    file = File.join(@dir, 'model.gguf')
    File.write(file, 'weights')
    mine = Citron::Server.disk_fingerprint(file, nil, nil, false)
    lib = File.expand_path('../lib/citron/server', __dir__)
    other = IO.popen([RbConfig.ruby, '-e', "require #{lib.dump}; print Citron::Server.disk_fingerprint(#{file.dump}, nil, nil, false)"], &:read)
    assert_equal mine, other
    refute_equal mine, Citron::Server.disk_fingerprint(file, nil, nil, true)
  end

  def test_pins_survive_a_restart
    opening = (0...16_384).to_a
    with_cache(disk, pins: 2) do |c|
      warm(c, opening + [1,2,3], 'A')
      warm(c, opening + [4,5,6], 'B')
      assert_equal [16_384], c.store.pins.map { |pin| pin.tokens.size }
      c.store.persist(deadline)
    end
    with_cache(disk, pins: 2) do |c|
      n, o = warm(c, opening + [7,8,9], 'C')
      assert_equal [16_384, 'pin'], [n, o.path]
    end
  end

  # A shutdown writes the newest entry first.
  def test_saving_a_shorter_history_keeps_the_longer_one
    tier = disk
    entry = ->(tokens) { Citron::PromptCache::Parked.new('K', tokens, [], nil, nil, {}, 100, true, nil) }
    tier.save(entry.call((1..5000).to_a))
    tier.save(entry.call((1..3000).to_a))
    assert_equal 2, tier.occupancy[:disk_entries]
    tier.save(entry.call((1..6000).to_a))
    assert_equal 1, tier.occupancy[:disk_entries]
  end
end
