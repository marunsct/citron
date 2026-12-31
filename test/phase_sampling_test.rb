require 'minitest/autorun'
require 'minitest/mock'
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
  def tagged
    tags = {'<think>' => [OPEN], '</think>' => [CLOSE]}
    Citron::Vocab.stub(:tokens, ->(_, text) { tags.fetch(text) }) { yield }
  end

  # Logits that never favour the forced tokens.
  def any_row = row([5, 6, 7], [3.0, 2.0, 1.0])

  def test_budget_forces_the_message_and_close_then_answers
    base = Citron::Sampling.new(temperature: 0, top_p: 1).steer(budget: 2, budget_ids: [40, 41, CLOSE])
    state = tagged { base.for_generation(nil, [OPEN]) }
    out = []
    7.times do
      id = state.sample(any_row, Random.new(1))
      out << id
      state = state.after_token(id)
    end
    # Two tokens of its own, the message and </think>, then the answer samples freely.
    assert_equal [5, 5, 40, 41, CLOSE, 5, 5], out
    assert_nil state.forcing
  end

  def test_a_natural_close_ends_the_budget_and_zero_budget_closes_at_once
    base = Citron::Sampling.new(temperature: 0, top_p: 1).steer(budget: 3, budget_ids: [CLOSE])
    state = tagged { base.for_generation(nil, [OPEN]) }
    state = state.after_token(5).after_token(CLOSE)
    assert_nil state.forcing
    assert_equal 5, state.sample(any_row, Random.new(1))
    5.times { state = state.after_token(5) }
    assert_nil state.forcing # The answer has no budget.
    zero = tagged { Citron::Sampling.new(temperature: 1).steer(budget: 0, budget_ids: [CLOSE]).for_generation(nil, [OPEN]) }
    assert_equal({CLOSE => 1.0}, zero.target(any_row))
    # Outside thinking (effort off, or the block already closed) the budget is idle.
    closed = tagged { Citron::Sampling.new(temperature: 0).steer(budget: 0, budget_ids: [CLOSE]).for_generation(nil, [OPEN, CLOSE]) }
    assert_nil closed.forcing
  end

  def test_answer_opening_is_forced_after_thinking_and_banned_tokens_never_sampled
    base = Citron::Sampling.new(temperature: 0, top_p: 1).steer(answer_ids: [50, 51])
    thinking = tagged { base.for_generation(nil, [OPEN]) }
    assert_nil thinking.forcing
    answer = thinking.after_token(CLOSE)
    assert_equal [50, 51], answer.forcing
    assert_equal 50, answer.sample(any_row, Random.new(1))
    assert_equal 51, answer.after_token(50).sample(any_row, Random.new(1))
    assert_equal 5, answer.after_token(50).after_token(51).sample(any_row, Random.new(1))
    off = tagged { base.for_generation(nil, [OPEN, CLOSE]) }
    assert_equal [50, 51], off.forcing
    banned = Citron::Sampling.new(temperature: 0, top_k: 1).steer(banned: [5])
    assert_equal({6 => 1.0}, banned.target(any_row))
    assert_equal 1.0, banned.proposal([5, 6], [9.0, 1.0]).fetch(6)
    # Unsteered sampling is the same object as before.
    plain = Citron::Sampling.new
    assert_same plain, plain.steer
    assert_same plain, tagged { plain.for_generation(nil, [OPEN]) }
  end

  def test_drafter_proposes_forced_tokens_and_stops_outside_its_candidates
    state = Citron::Sampling.new(temperature: 1).steer(answer_ids: [3, 99, 4])
    state = tagged { state.for_generation(nil, [OPEN, CLOSE]) }
    ids = (1..16).to_a
    first = lattice(ids, [0.0] * 16)
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| first * 4 }
    proposals = Citron::DFlash2.propose(handle, 0, 9, 5, state, Random.new(1), 0)
    # 99 is no drafter candidate: proposing stops after it.
    assert_equal [3, 99], proposals.map(&:first)
    good, next_id, = Citron::DFlash2.accept(proposals, [any_row] * 3, state, Random.new(2))
    assert_equal [2, 4], [good, next_id]
  end

  END_ID, CALL_END = 70, 71

  def guarded(temperature: 0, **options)
    base = Citron::Sampling.new(temperature: temperature, top_p: 1).steer(guard: [END_ID, 72], call_end: CALL_END, **options)
    tagged { base.for_generation(nil, [OPEN]) }
  end

  def test_an_end_token_closes_the_reasoning_instead_of_the_reply
    ending = row([END_ID, 5, 6], [9.0, 2.0, 1.0])
    state = guarded
    assert_equal({CLOSE => 1.0}, state.target(ending))
    assert_equal({CLOSE => 1.0}, state.proposal([5, END_ID], [1.0, 9.0]))
    # In the answer it ends the reply.
    assert_equal({END_ID => 1.0}, state.after_token(CLOSE).target(ending))
    # Sampled: </think> takes the whole mass of the end tokens and its own.
    state = guarded(temperature: 1)
    rows = row([END_ID, 5, CLOSE, 72], [2.0, 1.5, 1.0, 0.5])
    plain = Citron::Sampling.new(temperature: 1, top_p: 1).target(rows)
    moved = state.target(rows)
    assert_in_delta plain.values_at(END_ID, CLOSE, 72).sum, moved[CLOSE], 1e-12
    assert_in_delta plain[5], moved[5], 1e-12
    assert_equal [5, CLOSE], moved.keys.sort
    # Without a guard nothing moves.
    assert_equal({END_ID => 1.0}, tagged { Citron::Sampling.new(temperature: 0, reasoning_temperature: 0).for_generation(nil, [OPEN]) }.target(ending))
  end

  def test_a_call_in_the_reasoning_may_still_end_the_reply
    ending = row([END_ID, 5], [9.0, 2.0])
    state = guarded.after_token(CALL_END)
    assert_equal({END_ID => 1.0}, state.target(ending))
    assert_equal({CLOSE => 1.0}, state.after_token(5).target(ending))
    budgeted = guarded(budget: 5, budget_ids: [CLOSE]).after_token(CALL_END)
    assert_equal({END_ID => 1.0}, budgeted.target(ending))
    assert_equal({CLOSE => 1.0}, budgeted.after_token(5).target(ending))
  end

  # With the guard a drafted reply is distributed as an undrafted one.
  def test_the_guard_is_exact_with_a_drafter
    state = guarded(temperature: 1)
    judged = row([END_ID, 5, 6, CLOSE], [2.0, 1.8, 1.0, 0.2])
    expected = state.target(judged)
    [[END_ID, 5], [CLOSE, 6], [6, 7]].each do |ids|
      q = state.proposal(ids, [1.0, 0.5])
      random, seen = Random.new(3), Hash.new(0)
      60_000.times do
        token = Citron::Sampling.draw(q, random)
        good, correction, = Citron::DFlash2.accept([[token, q]], [judged, judged], state, random)
        seen[good == 1 ? token : correction] += 1
      end
      refute seen.key?(END_ID)
      expected.each { |token, p| assert_in_delta p, seen[token]/60_000.0, 0.01 }
    end
  end

  def test_a_client_may_end_the_reasoning
    control = Struct.new(:reasoning_ended?).new(false)
    base = Citron::Sampling.new(temperature: 0).steer(control: control, budget_ids: [40, CLOSE])
    state = tagged { base.for_generation(nil, [OPEN]) }
    assert_same state, state.after_token(5)
    control[0] = true
    state = state.after_token(5)
    assert_equal [40, CLOSE], state.forcing
    answer = state.after_token(40).after_token(CLOSE)
    assert_nil answer.forcing
    assert_same answer, answer.after_token(5)
    # Before the first token too.
    assert_equal [40, CLOSE], tagged { base.for_generation(nil, [OPEN]) }.forcing
    assert_raises(ArgumentError) { Citron::Sampling.new.steer(control: control) }
  end

  def test_reasoning_that_repeats_itself_is_closed
    loops = Citron::ThinkingLoop
    phrase = (1..50).to_a
    base = Citron::Sampling.new(temperature: 0).steer(watch: true, budget_ids: [CLOSE])
    run = lambda do |tokens|
      state = tagged { base.for_generation(nil, [OPEN]) }
      tokens.each_with_index do |id, i|
        # A rejected draft leaves no trace.
        state.after_token(99).after_token(98) if i % 100 == 0
        state = state.after_token(id)
        return i+1 if state.forcing
      end
      nil
    end
    # The first check at or after 3,000 tokens.
    assert_equal 3072, run.(phrase * 100)
    random = Random.new(1)
    own = Array.new(6000) { random.rand(1..80) }
    assert_nil run.(own)
    # Four repeats of the same tokens within the last 1,024 at a check.
    assert_equal 4096, run.(own.first(3700) + phrase * 20)
    # Text that repeats without being a loop: a rule of dashes, a row of zeros,
    # a line that is quoted again and again.
    other = Array.new(1024) { random.rand(100_000) }
    with = ->(*parts) { other.dup.tap { |list| parts.each { |at, tokens| list[at, tokens.size] = tokens } } }
    line = phrase.first(20)
    [with.([500, [42]*200]), with.([500, [7, 8]*60]), with.(*(0..9).map { |i| [i*100, line] })].each { |tokens| refute loops.in?(tokens) }
    [[42], [7, 8], phrase, (1..200).to_a].each { |unit| assert loops.in?(unit.cycle.first(1024)) }
    assert loops.in?(with.([200, phrase*8]))
    trail = own.reduce(loops::Trail.start) { |at, id| at.add(id) }
    assert_equal [6000, own.last(1024)], [trail.count, trail.last(1024)]
    kept = 0
    kept += 1 while (trail = trail.before)
    assert_operator kept, :<=, 2*loops::WINDOW, 'old tokens are let go'
  end
end
