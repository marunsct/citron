require 'minitest/autorun'
require 'tmpdir'
require_relative 'support/fake_gpu'

# POST /v1/cache/release: what becomes of the conversations of a finished key.
class ReleaseTest < Minitest::Test
  include FakeGpu

  def keys(cache) = cache.slots.times.map { |s| cache.send(:slot_key, s) }

  def test_a_released_conversation_makes_way_first_and_is_not_parked
    fake_cache(slots: 3) do |cache, _|
      ids = %w[a b c].to_h { |key| [key, text(100)] }
      ids.each { |key, tokens| warm(cache, tokens, key) }
      assert_equal({released: 0, bytes: 0}, cache.release(['b']))
      # Though a was used less recently.
      warm(cache, text(100), 'd')
      assert_equal %w[a c d], keys(cache).sort
      assert_empty parked(cache)
      # The next request of the key takes the release back.
      cache.release(['c'])
      assert_equal 'live', warm(cache, ids['c']+[1], 'c').path
      warm(cache, text(100), 'e')
      assert_equal ['a'], parked(cache).map(&:key)
      assert_equal 2, cache.stats.to_h[:releases]
    end
  end

  def test_what_is_parked_of_a_released_key_goes
    fake_cache(slots: 1) do |cache, _|
      mine, other = text(100), text(100)
      warm(cache, mine, 'a')
      warm(cache, text(100), 'a')
      warm(cache, other, 'b')
      held = parked(cache).sum(&:bytes)
      assert_equal({released: 2, bytes: held}, cache.release(['a']))
      assert_empty parked(cache)
      assert_equal 'none', warm(cache, mine+[1], 'a').path
      assert_equal 'parked', warm(cache, other+[1], 'b').path
    end
  end

  # One that is released while it runs is finished all the same.
  def test_a_release_during_a_request
    fake_cache(slots: 1) do |cache, _|
      request = Fiber.new { warm(cache, text(9000), 'a', pause: ->(*) { Fiber.yield }) }
      request.resume
      cache.release(['a'])
      request.resume while request.alive?
      warm(cache, text(100), 'b')
      assert_empty parked(cache)
    end
  end

  def test_disk_entries_go_too_and_none_is_written
    Dir.mktmpdir do |dir|
      disk = -> { Citron::DiskTier.new(dir, max_mib: 64, ttl_hours: 1, fingerprint: 'f') }
      ids = text(100)
      persist = ->(cache) { cache.persist(disk.call, Float::INFINITY) }
      fake_cache do |cache, _|
        %w[a b].each { |key| warm(cache, ids, key) }
        cache.release(['b'])
        assert_equal 1, persist.(cache)
      end
      fake_cache do |cache, _|
        cache.disk = disk.call
        assert_equal 1, cache.release(['a'])[:released]
        assert_equal ['none', 0], [warm(cache, ids, 'a').path, disk.call.size]
      end
    end
  end

  def test_the_keys_remembered_are_bounded
    fake_cache do |cache, _|
      cache.release((1..5000).map(&:to_s))
      assert_equal 4096, cache.instance_variable_get(:@released).size
    end
  end
end
