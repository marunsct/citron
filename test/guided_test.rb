require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/chat'
require_relative '../lib/citron/dflash2'
require_relative '../lib/citron/guided/request'

# Guided output: what the grammar accepts, which tokens it allows, and that a
# drafter changes nothing about the replies.
class GuidedTest < Minitest::Test
  include Citron
  Schema, Acceptor, Json, ToolCall = Guided::Schema, Guided::Acceptor, Guided::Json, Guided::ToolCall

  PERSON = {
    'type' => 'object', 'additionalProperties' => false, 'required' => %w[name age],
    'properties' => {
      'name' => {'type' => 'string', 'description' => 'Any'}, 'age' => {'type' => 'integer'},
      'mood' => {'enum' => ['good', 'bad', 3, nil]}, 'tags' => {'type' => 'array', 'items' => {'type' => %w[string null]}},
      'home' => {'anyOf' => [{'$ref' => '#/$defs/place'}, {'type' => 'boolean'}]}
    },
    '$defs' => {'place' => {'type' => 'object', 'properties' => {'x' => {'type' => 'number'}, 'kind' => {'const' => 'flat'}}, 'required' => ['kind']}}
  }.freeze

  def json(schema) = Acceptor.of(Json::BLANK, Schema.compile(schema, 'response_format'), Json::BLANK)

  # Whether text is a whole value.
  def takes?(schema, text) = !!json(schema).advance(text)&.complete?

  def test_what_a_schema_takes
    yes = ['{"name":"A","age":3}', "\n\n{\n  \"age\": -10,\n  \"name\": \"\"\n}\n", '{"name":"\u00e9\ud83d\ude00\\n","age":0,"mood":null}',
           '{"tags":["a",null],"age":1,"name":"x","home":{"kind":"flat","x":1.5e-3,"other":[{}]}}', '{"name":"ü","age":1,"home":false,"mood":3}']
    no = ['{"name":"A"}', '{"name":"A","age":3.5}', '{"name":"A","age":3,"zip":1}', '{"name":"A","age":3,"name":"B"}', '{"name":"A","age":03}',
          '{"name":"A","age":3,"mood":"so"}', '{"name":"A","age":3,}', '{"name":"\ud83d","age":3}', "{\"name\":\"a\nb\",\"age\":3}",
          '{"name":"A","age":3,"home":{"x":1}}', '{"name":"A","age":3}{', '[]', '']
    yes.each { |text| assert takes?(PERSON, text), text }
    no.each { |text| refute takes?(PERSON, text), text }
    # Undeclared properties are allowed unless the schema says no, but no
    # second spelling of a declared one.
    open = {'properties' => {'a' => {'type' => 'integer'}}}
    ['{}', '{"a":1,"b":[{"c":null}]}', '{"ab":1,"":2}'].each_with_index { |text, i| assert_equal i < 2, takes?(open, text), text }
    refute takes?(open, '{"a":"x"}')
    refute takes?(open, '{"\u0061":"x"}')
    assert takes?({'type' => 'object'}, '{"deep":[[[{"a":{}}]]]}')
    assert takes?({'type' => 'array', 'items' => {'type' => 'integer'}}, '[1, 2,3 ]')
    assert takes?({}, 'null')
    assert takes?({'type' => 'string', 'enum' => ['a', 1]}, '"a"')
    refute takes?({'type' => 'string', 'enum' => ['a', 1]}, '1')
  end

  def test_unsupported_keywords_are_named
    {{'type' => 'string', 'pattern' => 'a+'} => 'pattern', {'properties' => {'x' => {'type' => 'integer', 'minimum' => 1}}} => 'minimum at /properties/x',
     {'oneOf' => [{}]} => 'oneOf', {'allOf' => [{}]} => 'allOf', {'not' => {}} => 'not', {'format' => 'date'} => 'format',
     {'type' => 'object', 'anyOf' => [{}]} => 'anyOf next to type', {'items' => {'$ref' => '#'}} => 'recursive $ref',
     {'$ref' => '#/$defs/a', '$defs' => {'a' => {'items' => {'$ref' => '#/$defs/a'}}}} => 'recursive $ref'}.each do |schema, name|
      e = assert_raises(RequestError) { Schema.compile(schema, 'response_format') }
      assert_equal ['guided_schema_unsupported', 'response_format', 400], [e.code, e.param, e.status]
      assert_includes e.message, "support #{name}"
    end
    [{'type' => 'text'}, {'type' => 'object', 'required' => ['a'], 'additionalProperties' => false}, {'enum' => []}, {'$ref' => '#/no'}, 7].each do |schema|
      assert_equal 'invalid_request', assert_raises(RequestError) { Schema.compile(schema, 'response_format') }.code
    end
  end

  # Write a random text byte by byte, each one the acceptor takes, until it is
  # complete. Mostly bytes that lead on, or strings and nesting never end.
  # words: longer texts to try too.
  def walk(state, random, words: [], limit: 600)
    text = ''.b
    limit.times do
      return text if state.complete? && random.rand < 0.4
      if random.rand < 0.2 && (word = words.sample(random: random)) && (after = state.advance(word))
        text << word
        state = after
        next
      end
      options = (0..255).filter_map { |byte| (after = state.advance(byte.chr)) && [byte, after] }
      return text if options.empty? && state.complete?
      flunk "stuck after #{text.inspect}" if options.empty?
      onward = options.reject { |byte, after| after.equal?(state) || [9, 10, 13, 32].include?(byte) }
      closing = onward.select { |byte, _| '}]"</>'.include?(byte.chr) }
      from = random.rand
      byte, state = (from < 0.5 && !closing.empty? ? closing : from < 0.9 && !onward.empty? ? onward : options).sample(random: random)
      text << byte
    end
    nil
  end

  def test_whatever_the_grammar_writes_is_valid
    random = Random.new(3)
    done = 0
    [PERSON, {'type' => 'object'}, {'type' => %w[number string array]}, {'type' => 'array', 'items' => PERSON.except('$defs'), **PERSON.slice('$defs')}].each do |schema|
      40.times do
        text = walk(json(schema), random) or next
        text = text.force_encoding('UTF-8').scrub
        assert Schema.compile(schema, 'x').valid?(JSON.parse(text)), text
        done += 1
      end
    end
    assert_operator done, :>, 100
  end

  TOOLS = [
    {'type' => 'function', 'function' => {'name' => 'edit', 'strict' => true, 'parameters' => {
      'type' => 'object', 'required' => %w[path count],
      'properties' => {'path' => {'type' => 'string'}, 'count' => {'anyOf' => [{'type' => 'integer'}, {'type' => 'null'}]},
                       'mode' => {'enum' => %w[r w rw]}, 'both' => {'type' => ['string', 'object']}, 'opts' => {'type' => 'object', 'additionalProperties' => {'type' => 'boolean'}}}
    }}},
    {'type' => 'function', 'function' => {'name' => 'edits', 'parameters' => {'properties' => {'n' => {'type' => 'integer', 'minimum' => 3}, 'any' => {},
     'maybe' => {'anyOf' => [{'type' => 'integer'}, {'type' => 'null'}]}}}}},
    {'type' => 'function', 'function' => {'name' => 'none', 'strict' => true}}
  ].freeze

  def conversation(choice = 'auto', tools = TOOLS) = Chat.new([{'role' => 'user', 'content' => 'x'}], tools, choice)

  def request(chat, format = nil, **rest)
    Guided::Request.build(format, chat, pieces: PIECES, ends: [END_ID], call_start: START, call_end: STOP, relax: false, **rest)
  end

  def test_whatever_the_call_grammar_writes_parses_and_fits
    chat = conversation('required')
    guided = request(chat)
    random = Random.new(5)
    names = Hash.new(0)
    200.times do
      text = walk(guided.plan.call, random, words: ['</parameter>', "\n</parameter>\n", '</function>', '<parameter=', 'path>', "count>\n"]) or next
      call, result = chat.read_call(text.dup.force_encoding('UTF-8').scrub)
      assert_equal 'parsed', result, text
      names[call.dig(:function, :name)] += 1
    end
    assert_equal %w[edit edits none], names.keys.sort
    assert_operator names['edit'], :>, 20
  end

  def test_call_values
    chat = conversation
    request(chat)
    acceptor = request(chat).plan.call
    body = ->(*parameters, name: 'edit') { "\n<function=#{name}>\n#{parameters.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>\n" }
    args = ->(text) { JSON.parse(chat.read_call(text)[0].dig(:function, :arguments)) }
    text = body.(['count', '5'], ['path', "a </parameter> b\n</parameter>\n</function>"], ['mode', 'rw'], ['opts', '{"a": true}'], ['both', '{"z":1}'])
    assert acceptor.advance(text)&.complete?
    assert_equal({'count' => 5, 'path' => "a </parameter> b\n</parameter>\n</function>", 'mode' => 'rw', 'opts' => {'a' => true}, 'both' => {'z' => 1}}, args.(text))
    # An optional integer is one, not the text that parse_call's "type" rule leaves.
    assert_equal({'count' => nil, 'path' => ''}, args.(body.(['count', 'null'], ['path', ''])))
    [body.(['path', 'a']), body.(['path', 'a'], ['count', '5'], ['zip', '1']), body.(['path', 'a'], ['count', 'five']), body.(['path', 'a'], ['path', 'b'], ['count', '1']),
     body.(['path', 'a'], ['count', '1'], ['mode', 'x']), body.(name: 'delete')].each do |bad|
      refute acceptor.advance(bad)&.complete?, bad
    end
    # Not strict: declared names, values by their types only.
    assert acceptor.advance(body.(['n', '1'], ['any', 'x y'], name: 'edits'))&.complete?
    refute acceptor.advance(body.(['n', 'x'], name: 'edits'))&.complete?
    named = request(conversation({'type' => 'function', 'function' => {'name' => 'none'}})).plan.call
    assert named.advance(body.(name: 'none'))&.complete?
    refute named.advance("\n<function=e")
  end

  # Tokens of the tests, by text; ids from 1.
  TEXTS = ['{', '}', '"', '{"', '":', '", "', '"}', 'name', 'age', 'a', 'b', ' ', "\n", '1', '2', ',', ':', '<function=', 'none', 'edit', '>', '</function>',
           '{"name": "', '", "age": ', 'x"', 'me":', "\n\n{", '[', ']', 'hello'].freeze
  END_ID, START, STOP, CLOSE_ID, OPEN_ID, CONTROL = 100, 101, 102, 103, 104, 105

  PIECES = Object.new
  def PIECES.[](id) = {START => '<tool_call>', STOP => '</tool_call>', CLOSE_ID => '</think>', OPEN_ID => '<think>'}[id] || (TEXTS[id-1]&.b if id.between?(1, TEXTS.size))
  def PIECES.first(text) = TEXTS.each_index.select { |i| text.start_with?(TEXTS[i].b) }.max_by { |i| TEXTS[i].size }&.+(1)

  def id(text) = TEXTS.index(text)+1
  def row(*pairs) = pairs.flat_map { |text, logit| [text.is_a?(Integer) ? text : id(text), logit] }.pack('L<e'*pairs.size)

  NAME = {'type' => 'object', 'properties' => {'name' => {'type' => 'string'}, 'age' => {'type' => 'integer'}}, 'required' => %w[name age], 'additionalProperties' => false}.freeze

  def json_request(relax: false) = request(conversation('auto', []), {'type' => 'json_schema', 'json_schema' => {'schema' => NAME}}, relax: relax)
  def state(guided, **options) = Sampling.new(temperature: 0, reasoning: 'off', presence_penalty: 0, **options).steer(guide: guided.guide)
  def write(state, *texts) = texts.reduce(state) { |s, text| s.after_token(text.is_a?(Integer) ? text : id(text)) }

  def test_the_best_candidate_that_fits_is_taken
    guided = json_request
    start = state(guided)
    assert_equal({id('{"') => 1.0}, start.target(row(['hello', 9], [END_ID, 8], ['a', 7], ['{"', 6], ['{', 5])))
    # A token that spans several parts of the grammar, blanks included.
    assert_equal({id('{"name": "') => 1.0}, start.target(row(['[', 9], ['{"name": "', 5])))
    inside = write(start, '{"name": "', 'hello')
    assert_equal({id('", "age": ') => 1.0}, inside.target(row([END_ID, 9], ['"}', 8], ['", "age": ', 7], ['a', 1])))
    # Top-k counts what may come, not what the model returned.
    sampled = state(guided, temperature: 1, top_k: 2, top_p: 1).then { |s| write(s, '{"name": "') }
    assert_equal [id('hello'), id('a')], sampled.target(row([END_ID, 9], ["\n", 8.5], [CONTROL, 8], ['hello', 7], ['a', 7], ['b', 6])).keys
    # The end comes only once the value is whole.
    whole = write(inside, '", "age": ', '1', '}')
    assert_equal({END_ID => 1.0}, whole.target(row(['a', 9], [END_ID, 1])))
    assert_nil whole.after_token(END_ID).instance_variable_get(:@guide)
    assert_equal [0, 0, nil], [guided.report.forced, guided.report.fallbacks, guided.report.failed]
  end

  def test_what_is_certain_is_written_when_no_candidate_fits
    guided = json_request
    s = write(state(guided), '{"name": "', 'x"', ',', '"')
    bad = row(['hello', 9], ['b', 8])
    out = +''
    # age is the only property left, and required.
    until (token = s.target(bad)) && guided.report.failed
      assert_equal 1, token.size
      out << TEXTS[token.keys[0]-1]
      s = s.after_token(token.keys[0])
    end
    assert_equal 'age":', out
    assert_equal({END_ID => 1.0}, token, 'a failed reply ends; nothing raises in the decode step')
    assert_equal 2, guided.report.forced, 'age and ":'
    assert_match(/likeliest/, guided.report.failed)
    refute guided.valid?('{"name":"x","age":', 0, false)
    # A whole value with no fitting candidate just ends.
    guided = json_request
    s = write(state(guided), '{"name": "', 'x"', ',', '"', 'age', '":', '1', '}')
    assert_equal({END_ID => 1.0}, s.target(bad))
    assert_equal [1, nil], [guided.report.forced, guided.report.failed]
  end

  # What only the order of the properties leaves open is no reason to fail.
  def test_structure_goes_on_where_no_candidate_fits
    lead = ->(schema, text) { json(schema).advance(text).lead }
    schema = {'type' => 'object', 'additionalProperties' => false, 'required' => %w[late early], 'properties' => {
      'extra' => {'type' => 'number'}, 'early' => {'type' => 'integer'}, 'late' => {'type' => 'array', 'items' => {'enum' => %w[low high]}}, 'last' => {'type' => 'string'}
    }}
    assert_equal '"early"', lead.(schema, '{'), 'a required one, in the order of the schema'
    assert_equal '"late"', lead.(schema, '{"early": 3, ')
    assert_equal 'arly"', lead.(schema, '{"e')
    assert_equal ']', lead.(schema, '{"late": ["low"')
    assert_equal ',', lead.(schema, '{"early": -12'), 'a number ends where nothing makes it longer'
    assert_equal '}', lead.(schema, '{"early": 1, "late": []')
    assert_equal '"extra"', lead.(schema, '{"early": 1, "late": [], ')
    assert_equal '\\', lead.(schema, '{"last": "\\')
    # No value is made up, and no name.
    ['{"early": ', '{"early": -', '{"extra": 1.', '{"late": [', '{"late": ["', '{"last": "a', '{"last": "\\u00'].each { |text| assert_nil lead.(schema, text), text }
    open = {'type' => 'object', 'properties' => {'a' => {'type' => 'integer'}}}
    assert_equal '}', lead.(open, '{')
    assert_equal '"a"', lead.(open, '{"b": 1, ')
    assert_nil lead.(open, '{"a": 1, ')
    # Between two objects only the model can choose; not once one is begun.
    either = {'anyOf' => %w[error result].map { |name| {'type' => 'object', 'additionalProperties' => false, 'required' => [name], 'properties' => {name => {'type' => 'integer'}}} }}
    assert_nil lead.(either, '{')
    assert_equal 'ror"', lead.(either, '{"er')
    assert_nil lead.(open, '{"ab')
    # Calls alike.
    call = request(conversation).plan.call
    assert_nil call.advance('<function=').lead
    after = ->(text) { call.advance("<function=edit>\n#{text}").lead }
    assert_equal '<parameter=path>', after.('')
    assert_equal '<parameter=count>', after.("<parameter=path>\nx\n</parameter>\n")
    assert_equal '</function>', after.("<parameter=path>\nx\n</parameter>\n<parameter=count>\n1\n</parameter>\n")
    assert_equal '</parameter>', after.("<parameter=count>\n12")
  end

  # Values from a model, everything else against its will: whatever the
  # schema, the reply is finished and valid.
  def test_a_model_that_knows_no_name_of_the_schema_still_answers
    random = Random.new(9)
    [PERSON, {'type' => 'array', 'items' => PERSON.except('$defs'), **PERSON.slice('$defs')}].each do |schema|
      60.times do
        state, text = json(schema), ''.b
        until state.complete?
          bytes = state.forced
          bytes = state.lead.to_s if bytes.empty?
          if bytes.empty?
            # A value: any byte that may come.
            bytes = (0..255).map(&:chr).select { |byte| (after = state.advance(byte)) && !after.equal?(state) && !" \n\r\t".include?(byte) }.sample(random: random)
          end
          state = state.advance(bytes)
          text << bytes
          flunk "no end: #{text}" if text.bytesize > 4000
        end
        assert Schema.compile(schema, 'x').valid?(JSON.parse(text.force_encoding('UTF-8').scrub)), text
      end
    end
  end

  def test_relax_goes_on_unguided_and_says_so
    guided = json_request(relax: true)
    s = write(state(guided), '{"name": "', 'x"', ',', '"', 'age', '":')
    assert_equal({id('hello') => 1.0}, s.target(row(['hello', 9], ['b', 8])))
    s = write(s, 'hello')
    assert_equal({END_ID => 1.0}, s.target(row([END_ID, 9], ['1', 8])))
    assert_equal [1, nil], [guided.report.fallbacks, guided.report.failed]
    refute guided.valid?('{"name":"x","age":1}', 0, false)
  end

  def test_a_fault_in_the_grammar_fails_the_reply_not_the_step
    guided = json_request
    s = state(guided)
    guided.plan.answer.stub(:take, ->(*) { raise 'bug' }) do
      assert_equal({END_ID => 1.0}, s.target(row(['{', 1])))
      assert_nil s.proposal([1.0], [1.0])
      s.after_token(1)
    end
    assert_equal 'RuntimeError: bug', guided.report.failed
  end

  def tagged(&block)
    Vocab.stub(:tokens, ->(_, text) { [{'<think>' => OPEN_ID, '</think>' => CLOSE_ID}.fetch(text)] }, &block)
  end

  def test_the_reasoning_is_free
    s = tagged { state(json_request).for_generation(nil, [OPEN_ID]) }
    any = row(['hello', 9], ['{', 1])
    assert_equal({id('hello') => 1.0}, s.target(any))
    s = write(s, 'hello', CLOSE_ID)
    assert_equal({id('{') => 1.0}, s.target(any))
    assert_equal({id('{') => 1.0}, tagged { state(json_request).for_generation(nil, [CLOSE_ID]) }.target(any))
  end

  def test_calls_are_guided_from_their_tag_on
    guided = request(conversation)
    s = state(guided)
    assert_equal({id('hello') => 1.0}, s.target(row(['hello', 9], ['{', 1])))
    assert_same s, write(s, 'hello', ',')
    s = write(s, START)
    assert_equal({id('<function=') => 1.0}, s.target(row(['hello', 9], [END_ID, 8], [STOP, 7], ['<function=', 1])))
    s = write(s, '<function=', 'none', '>')
    assert_equal({id('</function>') => 1.0}, s.target(row(['a', 9], [STOP, 8], ['</function>', 1])))
    s = write(s, '</function>')
    assert_equal({STOP => 1.0}, s.target(row([END_ID, 9], ['a', 8])))
    # Then anything, another call too.
    s = write(s, STOP)
    assert_equal({id('hello') => 1.0}, s.target(row(['hello', 9])))
    assert_equal({id("\n") => 1.0}, write(s, START).target(row(['hello', 9], ["\n", 8])))
    # Beside a JSON answer: that, or calls, and after a call nothing else.
    guided = request(conversation, {'type' => 'json_object'})
    s = state(guided)
    assert_equal({START => 1.0}, s.target(row(['hello', 9], [START, 8], ['{', 7])))
    assert_equal({id('}') => 1.0}, write(s, "\n", '{').target(row([START, 9], ['}', 7])))
    s = write(s, "\n", START, '<function=', 'none', '>', '</function>', STOP)
    assert_equal({END_ID => 1.0}, s.target(row(['hello', 9], ['{', 8], [END_ID, 7])))
    # A forced opening (tool_choice) moves the guide along.
    s = Sampling.new(temperature: 0).steer(answer_ids: [START, id('<function=')], guide: request(conversation('required')).guide)
    s = tagged { s.for_generation(nil, [CLOSE_ID]) }
    assert_equal({START => 1.0}, s.target(row(['a', 1])))
    s = write(s, START, '<function=')
    assert_equal({id('edit') => 1.0}, s.target(row(['a', 9], ['edit', 1])))
  end

  # Not Array#hash, which differs from one run to the next.
  def seed_of(tokens) = tokens.reduce(77) { |seed, token| (seed*1_000_003 + token) & 0xffffffff }

  # A stand-in model: the candidates after a text, always the same for it.
  def candidates(tokens, count = 24)
    random = Random.new(seed_of(tokens))
    ids = (1..TEXTS.size).to_a.push(END_ID, START, CONTROL).shuffle(random: random).first(count)
    ids.map { |token| [token, random.rand * 4] }.sort_by { |_, logit| -logit }
  end

  def model_row(tokens) = candidates(tokens).flatten.pack('L<e'*24)

  # The drafter's forecast: as the model's, but off.
  def lattice(tokens)
    7.times.map do |i|
      random = Random.new(seed_of(tokens) + 99+i)
      ids = (1..TEXTS.size).to_a.push(END_ID).shuffle(random: random).first(16)
      (ids + Array.new(256) { random.rand * 3 }).pack('e*')
    end.join
  end

  class Model
    attr_reader :tokens
    attr_accessor :sampling
    def initialize(test) = (@test, @tokens = test, [0])
    def position = @tokens.size
    def step(token)
      @tokens << token
      @test.model_row(@tokens)
    end
    def verify(ids, minimum_keep:) = (@pending = ids).each_index.map { |i| @test.model_row(@tokens + ids.first(i+1)) }
    def commit(count, defer:) = @tokens.concat(@pending.first(count))
    def flush_deferred = nil
    def flush_injection = nil
    def inject(*, **) = nil
    def lattice(_position, _anchor) = @test.lattice(@tokens)
  end

  # A whole reply, with the drafter or token by token.
  def reply(sampling, seed, drafted, limit = 5)
    model, out = Model.new(self), []
    rng = Random.new(seed)
    anchor = sampling.sample(model_row(model.tokens), rng)
    Vocab.stub(:eog?, ->(_, token) { token == END_ID }) do
      if drafted
        DFlash2.decode(model, model, nil, anchor, limit, 1000, 8, sampling, rng, Random.new(seed+1), 0.0, nil) { |token| out << token }
      else
        while out.size < limit && anchor != END_ID
          out << anchor
          sampling = sampling.after_token(anchor)
          anchor = sampling.sample(model.step(anchor), rng)
        end
      end
    end
    out
  end

  def test_drafting_does_not_change_the_distribution_of_guided_replies
    schema = {'type' => 'object', 'properties' => {'a' => {'type' => 'integer'}, 'b' => {'type' => 'string'}}}
    guided = -> { request(conversation('auto', []), {'type' => 'json_schema', 'json_schema' => {'schema' => schema}}).guide }
    greedy = -> { Sampling.new(temperature: 0).steer(guide: guided.call) }
    20.times { |seed| assert_equal reply(greedy.call, seed, false, 12), reply(greedy.call, seed, true, 12) }
    count = 6_000
    sampled = -> { Sampling.new(temperature: 1.0, top_k: 3, top_p: 0.98).steer(guide: guided.call) }
    plain, drafted = [false, true].map { |draft| Array.new(count) { |i| reply(sampled.call, i + (draft ? count*3 : 0), draft, 4) }.tally }
    keys = plain.keys | drafted.keys
    assert_operator keys.size, :>, 10
    # Two samples of one distribution: chi-square over the replies seen often.
    often = keys.select { |key| plain[key].to_i + drafted[key].to_i >= 20 }
    chi = often.sum { |key| (plain[key].to_i - drafted[key].to_i)**2 / (plain[key].to_i + drafted[key].to_i).to_f }
    free = often.size
    assert_operator chi, :<, free + 4*Math.sqrt(2*free), "chi-square #{chi} for #{free} replies"
  end

  # DFlash2.accept against a guided target.
  def test_one_verdict_follows_the_guided_distribution
    s = write(state(json_request, temperature: 1, top_k: 5, top_p: 1), '{"name": "')
    judged = row([END_ID, 3], ['a', 2.0], ["\n", 1.9], ['b', 1.5], ['hello', 1.0], ['x"', 0.5])
    expected = s.target(judged)
    assert_equal ['a', 'b', 'hello', 'x"'].map { |t| id(t) }, expected.keys
    [{id('a') => 1.0}, {id('hello') => 0.7, id('b') => 0.3}, {END_ID => 0.5, id('x"') => 0.5}].each do |q|
      random = Random.new(11)
      seen = Hash.new(0)
      60_000.times do
        token = Sampling.draw(q, random)
        good, correction, = DFlash2.accept([[token, q]], [judged, judged], s, random)
        seen[good == 1 ? token : correction] += 1
      end
      expected.each { |token, p| assert_in_delta p, seen[token]/60_000.0, 0.01 }
      assert_equal 60_000, seen.values_at(*expected.keys).sum
    end
  end

  def test_the_drafter_stops_where_none_of_its_candidates_fits
    guided = json_request
    s = write(state(guided), '{"name": "', 'hello')
    block = ([id("\n"), END_ID, *Array.new(14, CONTROL)] + [0.0] * 256).pack('e*')
    trace = []
    assert_empty DFlash2.propose_lattice(block * 7, 1, 8, s, Random.new(1), 0.0, nil, trace: trace)
    assert_empty trace
    assert_nil guided.report.failed, 'only the target decides that nothing fits'
    window = DFlash2::AdaptiveWindow.new
    assert_empty DFlash2.propose_lattice(block * 7, 1, 8, s, Random.new(1), 0.35, window)
  end
end
