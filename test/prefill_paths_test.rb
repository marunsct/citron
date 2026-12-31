require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/recorded_gpu'
require_relative '../lib/citron/prompt_cache'

# Which groups and which dispatch widths compute a prompt, for one pass and
# for three, with and without a --stable-prefill grid.
class PrefillPathsTest < Minitest::Test
  LONGEST = 5000
  GRIDS = [nil, 512, 1024, 2048].freeze
  OPTIONS = {slots: 4, batched: true, batch: 2048, taps: [13,14,20,24,32], device_features: true, penalties: true,
             candidates: 64, loop_context: 65_536}.freeze

  def recorded(prompt_tokens = 0, &work)
    RecordedGpu.open(170_000, looped: RecordedGpu::Adapter.new, prompt_tokens: prompt_tokens, **OPTIONS, &work)
  end

  def groups_run(device) = device.passes.map { |path| path.split.drop(1).map(&:to_i) }.uniq

  def test_every_dispatch_runs_the_groups_of_its_kind
    # The prompt that records the graphs picks one of their tail widths.
    [0, 2048+128+5, 2048+256+3, 4096+1024+17].each do |prompt_tokens|
      recorded(prompt_tokens) do |v, device, groups|
        all = groups.each_index.to_a
        kinds = {3=>all, 1=>all.select { |i| groups[i].pass.zero? }}
        kinds.each do |loops, chain|
          v.rewind(0, nil)
          v.loops = loops
          v.rewind(0, nil)
          [1,3,4,8,16,32,128,129,255,512,640,2048,2049,5000].each do |n|
            device.passes.clear
            device.submissions.clear
            v.prefill([1]*n)
            # Prefill leaves out the last group, the output head.
            assert_equal [chain[0...-1]], groups_run(device), "#{loops} passes, #{n} tokens"
            refute_includes device.submissions.map(&:last), 1, "wide mode, #{n} tokens" if loops > 1
          end
          device.passes.clear
          v.step(1)
          assert_equal [chain], groups_run(device)
        end
      end
    end
  end

  # The verifier's own choice of widths without the work of a dispatch.
  class Widths < Citron::Qwen4Verifier
    attr_reader :dispatches
    attr_accessor :sampling
    def self.of(verifier)
      allocate.tap do |copy|
        verifier.instance_variables.each { |name| copy.instance_variable_set(name, verifier.instance_variable_get(name)) }
        copy.clear
      end
    end
    def clear
      @tokens, @position, @dispatches = [], 0, []
    end
    def loops=(n)
      @view = n > 1 ? @looped : @main
      @active, @capacity = @view.active, @view.capacity
    end
    def state_bytes(_ = nil) = 16
    def kv_bytes(n) = n
    def snapshot(into: nil) = [@position]
    def transfer_kv(*) = nil
    def rewind(n, _state)
      @tokens.slice!(n..)
      @position = n
    end
    def forward(ids, mode, _head)
      @dispatches << [@position, ids.size, mode]
      @tokens.concat(ids)
      @position += ids.size
    end
  end

  def test_the_widths_of_every_prompt_length_on_every_grid
    recorded do |verifier, _, _|
      rows = verifier.instance_variable_get(:@looped).active.filter_map { |g,_,_| g.prefill_rows if g.pass.positive? }.min
      assert_equal 128, rows
      GRIDS.product([1, 3]).each do |grid, loops|
        with_cache(verifier, grid) do |cache, target|
          prompt = (1..LONGEST+1).to_a
          longest = dispatches(cache, target, prompt, loops)
          (1..LONGEST).each do |n|
            run = dispatches(cache, target, prompt.first(n+1), loops)
            at = 0
            run.each do |from, width, mode|
              flunk "gap at #{at} of #{n}" unless from == at
              at += width
              flunk "a wide dispatch in a looped prompt of #{n}" if loops > 1 && (mode == 1 || width > rows)
              flunk "a dispatch over a grid point of #{n}" if grid && from/grid != (at-1)/grid
            end
            flunk "#{at} of #{n} tokens" unless at == n
            next unless grid
            # Up to the last grid point, a prompt's length changes nothing.
            stable = n - n%grid
            flunk "#{n} differs from a longer prompt" unless upto(run, stable) == upto(longest, stable)
          end
          wide = longest.count { |_,_,mode| mode == 1 }
          assert_equal(loops == 1 && [nil, 2048].include?(grid) ? 2 : 0, wide, "grid #{grid.inspect}, #{loops} passes")
        end
      end
    end
  end

  # Pausing more often changes when the dispatches of a prompt run, never
  # which ones: also from a position in the middle of an interval.
  def test_a_shorter_prefill_turn_runs_the_same_dispatches
    recorded do |verifier, _, _|
      prompt = (1..40_001).to_a
      runs = [nil, 2048, 4096, 6144].to_h do |turn|
        with_cache(verifier, nil, prefill_turn: turn) do |cache, target|
          pauses = 0
          list = [100, 2049, 6143, 8193, 8200, 10_241, 16_385, 23_456, 40_001].map do |n|
            [n, dispatches(cache, target, prompt.first(n), 1, pause: -> { pauses += 1 })]
          end
          # 5000 tokens of a history, and 20,000 more.
          target.clear
          start = prompt.first(5000)
          cache.generate(start, 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: 'k')
          target.dispatches.clear
          cache.generate(start + prompt.last(20_000), 0, sampling: Citron::Sampling.new, seed: 1, reuse: true, key: 'k')
          assert_equal 4999, target.dispatches.first.first
          [turn, [pauses, list << target.dispatches.dup]]
        end
      end
      runs.each { |turn, (_, list)| assert_equal runs[nil].last, list, "turns of #{turn.inspect}" }
      assert_equal runs.values.map(&:first).sort, runs.values_at(nil, 6144, 4096, 2048).map(&:first)
      assert_operator runs[4096].first, :>, runs[nil].first
      # A grid pauses at each of its points as it is.
      widths = [nil, 4096].map { |turn| with_cache(verifier, 2048, prefill_turn: turn) { |cache, target| dispatches(cache, target, prompt, 1) } }
      assert_equal(*widths)
    end
  end

  private

  def upto(run, position) = run.take_while { |from,_,_| from < position }

  def dispatches(cache, target, ids, loops, **options)
    target.clear
    cache.generate(ids, 0, sampling: Citron::Sampling.new, seed: 1, reuse: false, loops: loops, **options)
    target.dispatches
  end

  def with_cache(verifier, grid, **options)
    target = Widths.of(verifier)
    cache = Citron::Weights.stub(:loop_adapter, Object.new) do
      Citron::PromptCache.new(nil, nil, 170_000, looped: 'adapter', loop_context: 65_536, stable: grid, **options)
    end
    Citron::Qwen4Verifier.stub(:open, ->(*, **, &ready) { ready.call(target) }) { yield cache, target }
  ensure
    cache&.close
  end
end
