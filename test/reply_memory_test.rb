require 'minitest/autorun'
require_relative '../lib/citron/server/reply_memory'

class ReplyMemoryTest < Minitest::Test
  Memory = Citron::Server::ReplyMemory

  def reply(text, reasoning: nil, calls: nil) = {'role' => 'assistant', 'content' => text, 'reasoning_content' => reasoning, 'tool_calls' => calls}
  def call(id, arguments) = {'id' => id, 'type' => 'function', 'function' => {'name' => 'f', 'arguments' => arguments}}

  def user(text) = {'role' => 'user', 'content' => text}

  def test_a_reply_is_known_by_what_the_client_got
    memory = Memory.new
    memory.keep([reply("Hi \n", reasoning: ' a ', calls: [call('1', '{"b": [1.0, 2.5], "a": null}')])], [5, 6, 7], answer: false)
    found, = memory.find([reply('Hi', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})])])
    assert_equal [[5, 6, 7], false], [found.ids, found.answer]
    [reply('Hi', reasoning: 'a'), reply('Hi', reasoning: 'a', calls: [call('2', {'a' => nil, 'b' => [1, 2.5]})]),
     reply('Hi', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [[1, 2.5]]})]), reply('Hi', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})]),
     reply('Ho', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})]), reply("\xED\xA0\x80")].each { |other| assert_equal [nil], memory.find([other]) }
  end

  # The same words in other tokens elsewhere must not change a conversation.
  def test_a_reply_is_known_by_what_came_before_it
    memory = Memory.new
    first = [user('ready?'), reply('Yes.')]
    memory.keep(first, [1], answer: false)
    memory.keep([user('sure?'), reply('Yes.')], [2], answer: true)
    memory.keep([*first, user('again?'), reply("\n Yes.")], [3], answer: true)
    ids = ->(*messages) { memory.find(messages).map { |kept| kept&.ids } }
    assert_equal [nil, [1], nil, [3]], ids.(*first, user('again?'), reply('Yes.'))
    # What clients trim from an earlier reply makes no other place.
    assert_equal [nil, [1], nil, [3]], ids.(user('ready?'), reply(' Yes.'), user('again?'), reply('Yes.'))
    assert_equal [nil, [2]], ids.(user('sure?'), reply('Yes.'))
    assert_equal [nil, nil], ids.(user('ready'), reply('Yes.'))
    # Neither do two texts look like one, nor a tool's words like a user's.
    parts = ->(*texts) { {'role' => 'user', 'content' => texts.map { |text| {'type' => 'text', 'text' => text} }} }
    memory.keep([parts.('a', 'b'), reply('Yes.')], [4], answer: true)
    assert_equal [nil, [4]], ids.(parts.('a', 'b'), reply('Yes.'))
    [parts.('ab'), parts.('a', 'b', ''), user('ab'), parts.('a', 'b').merge('role' => 'tool')].each { |other| assert_equal [nil, nil], ids.(other, reply('Yes.')) }
    image = ->(url) { {'role' => 'user', 'content' => [{'type' => 'image_url', 'image_url' => {'url' => url}}]} }
    memory.keep([image.('data:1'), reply('Yes.')], [5], answer: true)
    assert_equal [[nil, [5]], [nil, nil]], %w[data:1 data:2].map { |url| ids.(image.(url), reply('Yes.')) }
  end

  def test_the_least_recently_used_make_way
    memory = Memory.new(replies: 2)
    memory.keep([reply('a')], [1], answer: true)
    memory.keep([reply('b')], [2], answer: true)
    memory.find([reply('a')])
    memory.keep([reply('c')], [3], answer: true)
    assert_equal [[1], nil, [3]], %w[a b c].map { |text| memory.find([reply(text)])[0]&.ids }
    memory = Memory.new(bytes: 40)
    20.times { |i| memory.keep([reply(i.to_s)], [i]*4, answer: true) }
    assert_equal 2, memory.size
    memory.keep([reply('huge')], [1]*100, answer: true)
    assert_equal 0, memory.size
    # The bytes of those that left, and of one kept twice, count no more.
    2.times { memory.keep([reply('z')], [1]*8, answer: true) }
    assert_equal 1, memory.size
  end
end
