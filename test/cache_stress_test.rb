require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/fake_gpu'

# Many requests over few keys and shared openings with a store that is always
# full. FakeGpu raises when the cache restores a state or rows that do not
# belong to the tokens. CITRON_STRESS_SEEDS=1-50 runs more seeds.
class CacheStressTest < Minitest::Test
  include FakeGpu

  FIRST, LAST = (ENV['CITRON_STRESS_SEEDS'] || '1-2').split('-').map(&:to_i)
  SEEDS = (FIRST..(LAST || FIRST))

  # Transfers let the other GPU's thread run, as real ones do.
  class SlowTarget < Target
    def prefill(ids, &block)
      sleep 0.0002
      super
    end

    def transfer_kv(n, data, stored = nil)
      rows = data.first(n) if stored
      sleep 0.0003
      raise 'rows changed during the upload' if stored && rows != data.first(n)
      super
    end
  end

  # A conversation goes on, sometimes from an earlier point.
  def next_turn(rng, convs, key, opening, own, back, more, longest)
    ids = convs[key] || opening+fresh(rng, own)
    ids = ids.first([ids.size-rng.rand(back), opening.size+100].max) if rng.rand < 0.2
    ids += fresh(rng, more)
    ids.size > longest ? convs.delete(key) : convs[key] = ids
    ids
  end

  def fresh(rng, range) = Array.new(rng.rand(range)) { rng.rand(1 << 30) }

  def report(error) = "#{error.class}: #{error.message} #{error.backtrace.grep(/citron/).first(4).join(' ')}"

  OPTIONS = [{}, {protect: false}, {stable: 2048}, {share: false}].freeze

  def test_two_gpus_share_one_store
    SEEDS.each do |seed|
      openings = Array.new(3) { text(9000) }
      # About 15 conversations of these sizes.
      store = fake_store(ram_mib: 3, park_thin: seed.odd?)
      errors = Queue.new
      # The watcher says when it trims.
      capture_io do
        fake_caches(gpus: 2, slots: 3, store: store, pins: 4, sync: true, capacity: 60_000, target: SlowTarget,
                    **OPTIONS[seed % OPTIONS.size]) do |caches, _, _|
          store.watch(0.01)
          convs, lock = {}, Mutex.new
          caches.each_with_index.map do |cache, gpu|
            Thread.new do
              rng = Random.new(seed*10+gpu)
              300.times do
                key = "k#{rng.rand(10)}"
                ids = lock.synchronize { next_turn(rng, convs, key, openings[rng.rand(3)], 500..6000, 8000, 50..3000, 40_000) }
                case rng.rand(12)
                when 0 then nil while cache.sync_step
                when 10 then store.release([key])
                when 11 then warm(cache, ids, key, pin: 8192+rng.rand(1000))
                when 1
                  idle = cache.residents.reject { |r| r.busy || r.size.zero? }.sample(random: rng)
                  cache.move_out(idle.slot, idle.key, idle.size) if idle
                else warm(cache, ids, rng.rand < 0.1 ? nil : key)
                end
              rescue StandardError => e
                errors << report(e)
              end
            end
          end.each(&:join)
        end
      end
      assert_equal 0, errors.size, "seed #{seed}: #{errors.pop unless errors.empty?}"
      assert_operator store.stats.to_h[:paths]['parked'], :>, 0
    end
  end

  # The requests of one GPU take turns at their pauses, in any order, and
  # some are cancelled there.
  def test_interleaved_requests_of_one_gpu
    SEEDS.each do |seed|
      rng = Random.new(seed)
      openings = Array.new(3) { text(20_000) }
      errors = []
      done = 0
      fake_caches(slots: 4, store: fake_store(ram_mib: 8, park_thin: seed.odd?), pins: 4, sync: true, capacity: 120_000,
                  **OPTIONS[seed % OPTIONS.size]) do |(cache), _, store|
        convs = {}
        start = lambda do
          key = "k#{rng.rand(6)}"
          ids = next_turn(rng, convs, key, openings[rng.rand(3)], 500..30_000, 20_000, 50..12_000, 90_000)
          key = nil if rng.rand < 0.1
          cancelled = rng.rand < 0.1
          store.release(["k#{rng.rand(6)}"]) if rng.rand < 0.05
          pin = {pin: 20_000+rng.rand(500)} if rng.rand < 0.05
          Fiber.new do
            pauses = 0
            pause = lambda do |_ = nil|
              Fiber.yield
              raise Citron::PromptCache::Cancelled if cancelled && (pauses += 1) > 1
            end
            warm(cache, ids, key, pause: pause, **(pin || {}))
            :done
          rescue Citron::PromptCache::Cancelled
            :done
          rescue StandardError => e
            errors << report(e)
            :done
          end
        end
        active = []
        1500.times do
          active << start.call while active.size < 4 && rng.rand < 0.7
          next cache.sync_step if active.empty?
          fiber = active.sample(random: rng)
          next unless fiber.resume == :done
          active.delete(fiber)
          done += 1
        end
        active.each { |fiber| nil until fiber.resume == :done }
        assert_operator store.stats.to_h[:paths]['shared'], :>, 0 unless seed % OPTIONS.size == 3
      end
      assert_equal 0, errors.size, "seed #{seed}: #{errors.first}"
      assert_operator done, :>, 80
    end
  end
end
