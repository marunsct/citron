# Makes a FakeEngine serve from its cache what a prompt cache would: a prompt's
# common beginning with an earlier prompt and its reply.
class PrefixCache
  attr_reader :hits

  def initialize(engine)
    @histories, @hits = [], []
    engine.cached = lambda do |request|
      common = @histories.map { |old| old.zip(request.ids).take_while { |a, b| a == b }.size }.max || 0
      @hits << [common, @histories.last&.size]
      @histories << request.ids + request.reply
      [common, request.ids.size-1].min
    end
    @engine = engine
  end

  # Yields a callable that runs one turn with the reply given; test asserts
  # that every turn after the first starts with the whole history before it.
  def expect_hits(test)
    turns = 0
    yield(lambda do |reply, &turn|
      @engine.reply = reply
      turn.call
      common, history = @hits.last
      test.assert_equal history, common, "turn #{turns+1} departs from the one before" if turns.positive?
      turns += 1
    end)
    test.assert_operator turns, :>, 1
  end
end
