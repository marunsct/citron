require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/copy_draft'
require_relative '../lib/citron/draft_tally'
require_relative '../lib/citron/prompt_cache'

class CopyDraftTest < Minitest::Test
  CopyDraft, DFlash2, Sampling = Citron::CopyDraft, Citron::DFlash2, Citron::Sampling

  def test_proposes_what_followed_the_last_occurrence
    copy = CopyDraft.new
    tokens = [1, 2, 3, 4, 10, 11, 12, 13, 1, 2, 3, 4, 20, 21, 22, 23, 24, 7, 1, 2, 3]
    assert_equal [20, 21, 22, 23, 24, 7, 1], copy.start(tokens).propose(tokens, 4, 7)
    assert_equal [20, 21, 22], copy.start(tokens).propose(tokens, 4, 3)
    assert_nil copy.propose(tokens, 5, 7), 'these four never came before'
    assert_nil CopyDraft.new.start([1, 2]).propose([1, 2], 3, 7)
    # Too little follows the match.
    near = [1, 2, 3, 4, 1, 2, 3]
    assert_nil CopyDraft.new.start(near).propose(near, 4, 7)
    # Image tokens cannot be generated.
    image = [1, 2, 3, 4, 5, -6, 7, 8, 1, 2, 3]
    assert_nil CopyDraft.new.start(image).propose(image, 4, 7)
  end

  def test_follows_a_conversation_that_grows_and_is_cut_back
    random = Random.new(4)
    copy, tokens = CopyDraft.new, []
    400.times do
      case random.rand(10)
      when 0 then tokens = tokens.first(random.rand(tokens.size+1))
      when 1 then tokens = Array.new(random.rand(80)) { random.rand(6) }
      else tokens += Array.new(random.rand(60)) { random.rand(6) }
      end
      copy.start(tokens)
      anchor = random.rand(6)
      ids = copy.propose(tokens, anchor, 7) or next
      gram = tokens.last(3) + [anchor]
      # A true match, and the last one that had a next token.
      at = (4...tokens.size).select { |i| tokens[i-4, 4] == gram }
      assert(at.any? { |i| tokens[i, 7] == ids }, "#{ids} do not follow #{gram}")
    end
    # Indexing resumes where a conversation went on, and finds its last match.
    tokens = Array.new(3000) { random.rand(6) }
    copy = CopyDraft.new.start(tokens)
    copy.propose(tokens, 0, 7)
    tokens += [1, 2, 3, 4, 5, 0, 1, 2] * 2 + [1, 2, 3]
    assert_equal [5, 0, 1, 2, 1, 2, 3], copy.propose(tokens, 4, 7)
  end

  def test_a_long_prompt_is_indexed_over_several_rounds
    tokens = (0...CopyDraft::CHUNK*2+100).to_a
    tokens += tokens[-50, 4]
    copy = CopyDraft.new.start(tokens)
    before, anchor = tokens[0...-1], tokens.last
    2.times { assert_nil copy.propose(before, anchor, 7) }
    assert_equal tokens[-50, 7], copy.propose(before, anchor, 7)
  end

  def test_gives_way_to_a_better_drafter_and_comes_back
    tokens = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3]
    copy = CopyDraft.new.start(tokens)
    rounds = 0
    while copy.propose(tokens, 4, 7)
      copy.copied(0)
      copy.drafted(3)
      rounds += 1
      flunk 'copies nobody accepts were never dropped' if rounds > 20
    end
    waited = 0
    until copy.propose(tokens, 4, 7)
      copy.drafted(3)
      waited += 1
      flunk 'copying was never tried again' if waited > 1000
    end
    assert_operator waited, :>, 20
  end

  # A model that repeats itself: the next tokens mostly follow the text four
  # tokens back in a fixed song, with some doubt.
  class Model
    attr_reader :tokens, :flushed, :lattices
    SONG = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7].freeze
    def initialize(tokens) = (@tokens, @lattices, @deferred = tokens.dup, 0, false)
    def row(tokens)
      random = Random.new(tokens.last(3).reduce(7) { |h, t| h*31+t } + tokens.size/40)
      next_id = SONG[(tokens.size + tokens.size/40) % SONG.size]
      ids = (1..12).to_a
      ids.map { |id| [id, random.rand + (id == next_id ? 3 : 0)] }.sort_by { |_, logit| -logit }.flatten.pack('L<e'*12)
    end
    def position = @tokens.size
    def step(id) = (@tokens << id; row(@tokens))
    # Verification overwrites what a deferred injection has yet to read.
    def verify(ids, minimum_keep:)
      raise 'unread draft features overwritten' if @deferred
      @pending = ids
      ids.each_index.map { |i| row(@tokens + ids.first(i+1)) }
    end
    def commit(n, defer:) = @tokens.concat(@pending.first(n))
    def flush_deferred = nil
    def flush_injection = @deferred = false
    def inject(_position, _count, defer: false)
      raise 'unread draft features overwritten' if @deferred
      @deferred = defer
    end
    def lattice(_position, _anchor)
      @deferred = false
      @lattices += 1
      random = Random.new(@tokens.size)
      7.times.map { ((1..12).to_a.shuffle(random: random) + [90, 91, 92, 93] + Array.new(256) { random.rand }).pack('e*') }.join
    end
  end

  def reply(sampling, seed, limit, copy: nil, tally: nil, adaptive: nil)
    model, out, rng = Model.new([0, *Model::SONG, *Model::SONG, 0]), [], Random.new(seed)
    anchor = sampling.sample(model.row(model.tokens), rng)
    Citron::Vocab.stub(:eog?, false) do
      if copy == :none
        while out.size < limit
          out << anchor
          sampling = sampling.after_token(anchor)
          anchor = sampling.sample(model.step(anchor), rng)
        end
      else
        copy&.start(model.tokens)
        DFlash2.decode(model, model, nil, anchor, limit, 10_000, 8, sampling, rng, Random.new(seed+9), 0.35, adaptive, copy: copy, tally: tally) { |id| out << id }
      end
    end
    [out, model]
  end

  def test_greedy_replies_are_the_same_and_take_fewer_forecasts
    greedy = Sampling.new(temperature: 0)
    plain, = reply(greedy, 1, 200, copy: :none)
    drafted, model = reply(greedy, 1, 200)
    tally = Citron::DraftTally.new
    copied, copying = reply(greedy, 1, 200, copy: CopyDraft.new, tally: tally)
    assert_equal plain, drafted
    assert_equal plain, copied
    assert_operator tally.copies_accepted, :>, 50
    assert_operator copying.lattices, :<, model.lattices
    # With the adaptive window, which rests the drafter but not the copies.
    window = DFlash2::AdaptiveWindow.new
    assert_equal plain, reply(greedy, 1, 200, copy: CopyDraft.new, adaptive: window)[0]
  end

  def test_sampled_replies_keep_their_distribution
    sampling = Sampling.new(temperature: 1.0, top_k: 4, top_p: 1)
    count, tally = 6000, Citron::DraftTally.new
    copy = CopyDraft.new
    plain, copied = [:none, copy].map do |way|
      Array.new(count) { |seed| reply(sampling, seed + (way == copy ? count*5 : 0), 9, copy: way, tally: tally)[0] }
    end
    assert_operator tally.copied, :>, count, 'nothing was copied'
    # The tokens at each place, and pairs of neighbours.
    (0...9).each do |at|
      [1, 2].each do |size|
        next if at+size > 9
        seen = [plain, copied].map { |replies| replies.map { |r| r[at, size] }.tally }
        keys = (seen[0].keys | seen[1].keys).select { |key| seen.sum { |s| s[key].to_i } >= 20 }
        chi = keys.sum { |key| (seen[0][key].to_i - seen[1][key].to_i)**2 / seen.sum { |s| s[key].to_i }.to_f }
        assert_operator chi, :<, keys.size + 4.5*Math.sqrt(2*keys.size), "place #{at}, #{size} tokens"
      end
    end
  end

  # A copied token is a certain proposal, which verification must judge exactly.
  def test_a_certain_proposal_is_judged_exactly
    sampling = Sampling.new(temperature: 1.0, top_k: 3, top_p: 1.0)
    row = [[10, Math.log(0.6)], [11, Math.log(0.3)], [12, Math.log(0.1)]].flatten.pack('L<e'*3)
    random = Random.new(7)
    [10, 11, 12, 99].each do |guess|
      seen = Hash.new(0)
      60_000.times do
        good, correction, = DFlash2.accept([[guess, {guess => 1.0}]], [row, row], sampling, random)
        seen[good == 1 ? guess : correction] += 1
      end
      {10 => 0.6, 11 => 0.3, 12 => 0.1}.each { |id, p| assert_in_delta p, seen[id]/60_000.0, 0.01, "guess #{guess}" }
    end
  end

  def test_the_tally_counts_judged_tokens_only
    tally = Citron::DraftTally.new
    assert_nil tally.by_position
    trace = [[0.99, true], [0.5, true], [0.2, false], [0.1, false]]
    tally.judge(trace, 3, 1)
    tally.judge(trace, 3, 3)
    tally.judge(trace, 0, 0)
    assert_equal({[7, 1, 'reasoning', 'accepted'] => 2, [4, 2, 'reasoning', 'rejected'] => 1, [4, 2, 'reasoning', 'accepted'] => 1,
                  [1, 3, 'answer', 'accepted'] => 1}, tally.counts)
    assert_equal [[2, 2], [2, 1], [1, 1]], tally.by_position
    assert_equal 7, Citron::DraftTally.bin(1.0)
  end

  def test_copying_needs_a_drafter
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil, nil, 128, draft_copy: true) }
  end
end
