# What PromptCache relies on in a target (docs/engine-interface.md), as tests.
# A test class includes the parts its target offers and defines
#   with_target(slots) { |target| ... }
# with a target of at least 6000 tokens a slot. It checks what is kept where
# and what comes back in which order, not arithmetic: a stand-in has none.
module EngineContract
  PROMPT = (1..5000).to_a.freeze

  # One sequence, and its state in host memory.
  module Sequence
    def test_contract_prefill_covers_the_prompt_in_order
      with_target(1) do |target|
        assert_equal 0, target.position
        assert_equal [], target.tokens
        pieces = []
        target.prefill(PROMPT) { |first, n| pieces << [first, n] }
        target.prefill([7, 8]) { |first, n| pieces << [first, n] }
        # Each piece starts where the one before it ended.
        assert_equal 0, pieces.first.first
        pieces.each_cons(2) { |(first, n), (following, _)| assert_equal first+n, following }
        assert_equal PROMPT.size+2, pieces.last.sum
        assert_equal PROMPT + [7, 8], target.tokens
        assert_equal PROMPT.size+2, target.position
      end
    end

    def test_contract_a_step_appends_its_token_and_returns_candidates
      with_target(1) do |target|
        target.prefill([1, 2, 3]) { |*| }
        row = target.step(4)
        assert_equal [1, 2, 3, 4], target.tokens
        assert_candidates row
      end
    end

    # A state is good at the position it was taken, and nowhere else; nil
    # stands for the empty sequence.
    def test_contract_rewind_returns_to_a_snapshot
      with_target(1) do |target|
        target.prefill(PROMPT.first(100)) { |*| }
        state = target.snapshot
        target.prefill(PROMPT[100, 50]) { |*| }
        target.step(9)
        target.rewind(100, state)
        assert_equal PROMPT.first(100), target.tokens
        assert_equal 100, target.position
        # The state can be used again.
        target.step(5)
        target.rewind(100, state)
        assert_equal 100, target.position
        target.rewind(0, nil)
        assert_equal [], target.tokens
        target.prefill([4, 5]) { |*| }
        assert_equal [4, 5], target.tokens
      end
    end

    # Another slot, or GPU, takes over a conversation from what parking it
    # saved: the rows, the tokens and the state.
    def test_contract_a_conversation_resumes_from_host_memory
      with_target(1) do |target|
        target.prefill(PROMPT.first(200)) { |*| }
        rows = []
        target.transfer_kv(200, rows)
        refute_empty rows
        state = target.snapshot
        target.rewind(0, nil)
        target.prefill([1, 1]) { |*| }
        target.transfer_kv(200, rows, 200)
        target.tokens.replace(PROMPT.first(200))
        target.rewind(200, state)
        assert_equal 200, target.position
        assert_candidates target.step(3)
        assert_equal PROMPT.first(200) + [3], target.tokens
      end
    end

    def test_contract_sizes_grow_with_the_tokens
      with_target(1) do |target|
        assert_equal 0, target.kv_bytes(0)
        assert_operator target.kv_bytes(8192), :>, target.kv_bytes(4096)
        assert_operator target.state_bytes, :>, 0
      end
    end
  end

  # Several resident sequences and steps they share.
  module Slots
    def test_contract_a_swap_exchanges_two_sequences_whole
      with_target(3) do |target|
        target.prefill([1, 2, 3]) { |*| }
        target.swap_slot(2)
        assert_equal [], target.tokens
        assert_equal [1, 2, 3], target.slot_tokens(2)
        target.prefill([4, 5]) { |*| }
        assert_equal [4, 5], target.slot_tokens(0)
        target.swap_slot(2)
        assert_equal [1, 2, 3], target.tokens
        assert_equal 3, target.position
        assert_equal [4, 5], target.slot_tokens(2)
        assert_equal [], target.slot_tokens(1)
      end
    end

    # The rows come back in the order asked for, whichever slot is live.
    def test_contract_a_batched_step_advances_the_named_regions_only
      with_target(3) do |target|
        fill(target, 3)
        assert_equal [2, 3], target.batch_widths & [2, 3]
        assert_operator target.batch_widths.max, :<=, 8
        before = Array.new(3) { |region| target.slot_tokens(region).dup }
        sampling = Citron::Sampling.new(temperature: 0)
        rows = target.step_batch([[2, 50, sampling], [0, 60, sampling]])
        assert_equal 2, rows.size
        rows.each { |row| assert_candidates row }
        assert_equal before[2] + [50], target.slot_tokens(2)
        assert_equal before[1], target.slot_tokens(1)
        assert_equal before[0] + [60], target.tokens
        assert_equal before[0].size+1, target.position
        # A batched step and a step alone continue each other.
        target.step(61)
        assert_equal before[0] + [60, 61], target.tokens
      end
    end
  end

  # Growing and cutting host copies of KV rows (background copies).
  module Copies
    def test_contract_a_copy_of_rows_grows_and_shrinks
      with_target(1) do |target|
        target.prefill(PROMPT.first(300)) { |*| }
        rows = []
        target.append_kv(0, 200, rows)
        target.append_kv(200, 300, rows)
        target.truncate_kv(rows, 100)
        target.append_kv(100, 300, rows)
        state = target.snapshot
        target.rewind(0, nil)
        target.transfer_kv(300, rows, 300)
        target.tokens.replace(PROMPT.first(300))
        target.rewind(300, state)
        assert_equal 300, target.position
      end
    end
  end

  # Verification of a drafted block, of one sequence and of several at once.
  module Verification
    def test_contract_a_commit_keeps_the_accepted_prefix
      with_target(1) do |target|
        target.prefill([1, 2, 3]) { |*| }
        rows = target.verify([4, 5, 6, 7], minimum_keep: 1)
        assert_equal 4, rows.size
        rows.each { |row| assert_candidates row }
        # Nothing is decided until the commit, and nothing else may run.
        assert_equal [1, 2, 3], target.tokens
        assert_raises(RuntimeError) { target.step(9) }
        target.commit(2, defer: true)
        assert_equal [1, 2, 3, 4, 5], target.tokens
        assert_equal 5, target.position
        target.flush_deferred
        target.step(8)
        assert_equal [1, 2, 3, 4, 5, 8], target.tokens
      end
    end
  end

  module Segments
    def test_contract_segments_keep_a_prefix_each
      with_target(4) do |target|
        fill(target, 4)
        refute_empty target.segment_layouts
        sampling = Citron::Sampling.new(temperature: 0)
        target.segment_layouts.each do |count, width|
          assert_operator count*width, :<=, 8
          # Not the live slot first, nor in order.
          regions = [3, 0, 2, 1].first(count)
          before = regions.map { |region| target.slot_tokens(region).dup }
          blocks = regions.map { |region| Array.new(width) { |i| 100*(region+1) + i } }
          out = target.verify_segments(regions.zip(blocks).map { |region, block| [region, block, sampling] })
          assert_equal [width]*count, out.map(&:size)
          out.flatten.each { |row| assert_candidates row }
          assert_equal before, regions.map { |region| target.slot_tokens(region) }
          keep = Array.new(count) { |i| i % width + 1 }
          target.commit_segments(keep, defer: true)
          regions.each_with_index do |region, i|
            assert_equal before[i] + blocks[i].first(keep[i]), target.slot_tokens(region)
            assert_equal before[i].size+keep[i], target.slot_position(region)
          end
        end
        target.step(1)
      end
    end
  end

  private

  # A sequence of its own, of its own length, in every region.
  def fill(target, slots)
    (slots-1).downto(0) do |region|
      target.prefill((1..region+3).map { |i| 10*region + i }) { |*| }
      target.swap_slot(region)
    end
  end

  # (id, logit) pairs, eight bytes each.
  def assert_candidates(row)
    assert_kind_of String, row
    assert_operator row.bytesize, :>, 0
    assert_equal 0, row.bytesize % 8
  end
end
