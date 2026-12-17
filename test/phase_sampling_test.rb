require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class PhaseSamplingTest < Minitest::Test
  OPEN = 90
  CLOSE = 91

  def setup
    @answer = Citron::Sampling.new(temperature: 0, reasoning_temperature: 1, top_p: 1)
    tags = {'<think>' => [OPEN], '</think>' => [CLOSE]}
    Citron::Vocab.stub(:tokens, ->(_, text) { tags.fetch(text) }) do
      assert_same @answer, @answer.for_generation(nil, [OPEN, CLOSE])
      @thinking = @answer.for_generation(nil, [OPEN])
    end
  end

  def row(ids, logits)
    ids.zip(logits).flatten.pack('L<e' * ids.size)
  end

  def test_langfix_skips_reasoning_until_the_close_is_consumed
    tags = {'<think>' => [OPEN], '</think>' => [CLOSE], '<|im_start|>' => [92], '<|im_end|>' => [93]}
    Citron::Vocab.stub(:tokens, ->(_, text) { tags.fetch(text) }) do
      phase = Citron::LangFixPhase.new(nil, [92, OPEN, 1])
      proposed = phase.dup
      assert_equal [true, false, false], [1, CLOSE, 2].map { |id| proposed.consume(id) }
      assert phase.consume(1), 'a rejected speculative close must leave the request in reasoning'
      refute phase.consume(CLOSE)
      refute phase.consume(2)
      refute Citron::LangFixPhase.new(nil, [OPEN, CLOSE]).consume(1)
      refute Citron::LangFixPhase.new(nil, [OPEN, 93, 92, 2]).consume(1)
      plain = Citron::LangFixPhase.new(nil, [1])
      refute plain.consume(2)
      assert plain.consume(OPEN)
    end
  end

  def test_drafter_switches_after_proposing_close
    ids = [CLOSE, *(1..15)]
    logits = [20.0] + [0.0] * 15
    first = (ids + logits * 16).pack('e*')
    second = ((1..16).to_a + [0.0] * 256).pack('e*')
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| first + second }
    proposals = Citron::DFlash2.propose(handle, 0, 3, 3, @thinking, Random.new(1), 0)
    assert_equal CLOSE, proposals[0][0]
    assert_equal 16, proposals[0][1].size
    assert_equal [1, {1 => 1.0}], proposals[1]
  end

  # One lattice position: 16 candidate ids, then 16 rows of logits (one per predecessor).
  def lattice(ids, logits)
    (ids + logits * 16).pack('e*')
  end

  def test_lattice_is_reused_after_a_rejection_when_the_correction_is_a_candidate
    ids = (1..16).to_a
    # Position i prefers candidate i+1 after any predecessor except
    # candidate 5 (index 4), after which it prefers candidate 9.
    position = lambda do |i|
      rows = Array.new(16) { |pred| Array.new(16) { |c| c == (pred == 4 ? 8 : i) ? 20.0 : 0.0 } }
      (ids + rows.flatten).pack('e*')
    end
    raw = Array.new(7) { |i| position.call(i) }.join
    calls = 0
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| calls += 1; raw }
    sampling = Citron::Sampling.new(temperature: 0)
    carry = {}
    first = Citron::DFlash2.propose(handle, 0, 99, 8, sampling, Random.new(1), 0, carry: carry)
    assert_equal [1, 2, 3, 4, 5, 9, 7], first.map(&:first)
    # Two kept, the third replaced by candidate 5: positions 3.. follow it.
    Citron::DFlash2.carry_over(carry, 2, 7, 5, 8)
    reused = Citron::DFlash2.propose(handle, 3, 5, 8, sampling, Random.new(1), 0, carry: carry)
    assert_equal [9, 5, 9, 7], reused.map(&:first)
    assert_equal 1, calls
    # A correction outside the candidates, or too few positions left, drafts again.
    Citron::DFlash2.carry_over(carry, 1, 4, 77, 8)
    refute carry.key?(:reuse)
    Citron::DFlash2.carry_over(carry, 3, 4, 5, 8)
    refute carry.key?(:reuse)
    Citron::DFlash2.carry_over(carry, 4, 4, 5, 8)
    refute carry.key?(:reuse)
  end

  def test_drafter_applies_the_request_penalties_to_recent_tokens
    sampling = Citron::Sampling.new(temperature: 0, presence_penalty: 1.5)
    ids = (1..16).to_a
    first = lattice(ids, [5.0, 4.0] + [0.0] * 14)
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| first + first }
    plain = Citron::DFlash2.propose(handle, 0, 9, 3, sampling, Random.new(1), 0)
    assert_equal [1, 1], plain.map(&:first)
    # Token 1 was just generated: the target takes 1.5 off it, and so does the drafter.
    seen = Citron::DFlash2.propose(handle, 0, 9, 3, sampling, Random.new(1), 0, history: [7, 1])
    # Its own first proposal (2) then counts as recent for the second row.
    assert_equal [2, 1], seen.map(&:first)
    # The anchor joins the recent tokens too.
    chained = Citron::DFlash2.propose(handle, 0, 1, 3, sampling, Random.new(1), 0, history: [])
    assert_equal [2, 1], chained.map(&:first)
    repeat = Citron::Sampling.new(temperature: 0, presence_penalty: 0.0, repetition_penalty: 2.0)
    assert_equal [5.0, 2.0, -2.0], repeat.penalize([1, 2, 3], [5.0, 4.0, -1.0], [2, 3])
  end

  def test_drafter_proposes_within_the_request_nucleus
    sampling = Citron::Sampling.new(temperature: 1, top_p: 0.8, top_k: 20)
    ids = (1..16).to_a
    # Unsorted candidates: 3 and 1 hold about 0.49 each of the mass.
    logits = [10.0, 0.0, 10.0] + [6.0] * 13
    q = sampling.proposal(ids, logits)
    assert_equal [1, 3], q.keys.sort
    assert_in_delta 1.0, q.values.sum, 1e-9
    assert_equal [3], Citron::Sampling.new(temperature: 1, top_p: 1.0, top_k: 1).proposal(ids, [0.0, 1.0, 2.0] + [0.0] * 13).keys
    handle = Object.new
    block = lattice(ids, logits)
    handle.define_singleton_method(:lattice) { |_, _| block }
    100.times do |seed|
      id, dist = Citron::DFlash2.propose(handle, 0, 9, 2, sampling, Random.new(seed), 0).first
      assert_includes [1, 3], id
      assert_equal q, dist
    end
  end

  def test_sampled_adaptive_width_stops_on_the_first_proposal_that_does_not_pay
    confidences = [0.9, 0.05, 0.99, 0.99, 0.99, 0.99, 0.99]
    windows = [false, true].map do |causal|
      window = Citron::DFlash2::AdaptiveWindow.new(causal: causal)
      # Calibrate: every proposal is accepted, at a cost that grows slowly.
      12.times do
        window.choose([0.99] * 7, 0.35)
        window.observe(7, 0.010)
      end
      window.choose(confidences, 0.35)
    end
    # The greedy window may look past the weak proposal; the sampled one may not.
    assert_operator windows[0], :>=, windows[1]
    assert_operator windows[1], :<=, 1
  end

  def test_adaptive_width_rests_the_drafter_when_nothing_is_worth_verifying
    window = Citron::DFlash2::AdaptiveWindow.new(causal: true)
    12.times do
      window.choose([0.5] * 7, 0.35)
      window.observe(0, 0.010)
    end
    refute window.rest?
    rounds = 0
    until (resting = window.rest?) || rounds == 40
      window.observe(0, 0.010) if window.choose([0.01] * 7, 0.35).zero?
      rounds += 1
    end
    assert resting, 'the drafter never rested'
    assert_equal Citron::DFlash2::AdaptiveWindow::REST - 1, (1..200).take_while { window.rest? }.size
  end

  def test_verifier_switches_for_the_next_row_even_within_a_block
    rows = [row([CLOSE], [0]), row([1, 2], [1, 0]), row([2, 1], [1, 0])]
    rng = Random.new(1)
    proposals = [[CLOSE, {CLOSE => 1.0}], [1, {1 => 1.0}]]
    n, token, sampler = Citron::DFlash2.accept(proposals, rows, @thinking, rng)
    assert_equal [2, 2], [n, token]
    assert_same @answer, sampler
    assert_equal({2 => 1.0}, sampler.target(rows.last))

    # At temperature zero token 2 must be rejected in the first answer row.
    alternative = [proposals[0], [2, {2 => 1.0}]]
    fixed_draw = Object.new
    fixed_draw.define_singleton_method(:rand) { 0.01 }
    n, token, sampler = Citron::DFlash2.accept(alternative, rows, @thinking, fixed_draw)
    assert_equal [1, 1], [n, token]
    assert_same @answer, sampler

    # If the proposed close is rejected, later draft rows are discarded.
    n, token, sampler = Citron::DFlash2.accept(proposals, [row([3], [0])], @thinking, rng)
    assert_equal [0, 3], [n, token]
    assert_same @thinking, sampler.after_token(token)

    # A correction or bonus can itself end thinking before the next round.
    n, token, sampler = Citron::DFlash2.accept([], [rows.first], @thinking, rng)
    assert_equal [0, CLOSE], [n, token]
    assert_same @answer, sampler.after_token(token)
  end
end
