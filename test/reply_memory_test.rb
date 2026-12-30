require 'minitest/autorun'
require_relative '../lib/citron/server/reply_memory'

class ReplyMemoryTest < Minitest::Test
  Memory = Citron::Server::ReplyMemory

  def reply(text, reasoning: nil, calls: nil) = {'role' => 'assistant', 'content' => text, 'reasoning_content' => reasoning, 'tool_calls' => calls}
  def call(id, arguments) = {'id' => id, 'type' => 'function', 'function' => {'name' => 'f', 'arguments' => arguments}}

  def test_a_reply_is_known_by_what_the_client_got
    memory = Memory.new
    memory.keep(reply("Hi \n", reasoning: ' a ', calls: [call('1', '{"b": [1.0, 2.5], "a": null}')]), [5, 6, 7], answer: false)
    found = memory.find(reply('Hi', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})]))
    assert_equal [[5, 6, 7], false], [found.ids, found.answer]
    [reply('Hi', reasoning: 'a'), reply('Hi', reasoning: 'a', calls: [call('2', {'a' => nil, 'b' => [1, 2.5]})]),
     reply('Hi', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [[1, 2.5]]})]), reply('Hi', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})]),
     reply('Ho', reasoning: 'a', calls: [call('1', {'a' => nil, 'b' => [1, 2.5]})]), reply("\xED\xA0\x80")].each { |other| assert_nil memory.find(other) }
  end

  def test_the_least_recently_used_make_way
    memory = Memory.new(replies: 2)
    memory.keep(reply('a'), [1], answer: true)
    memory.keep(reply('b'), [2], answer: true)
    memory.find(reply('a'))
    memory.keep(reply('c'), [3], answer: true)
    assert_equal [[1], nil, [3]], %w[a b c].map { |text| memory.find(reply(text))&.ids }
    memory = Memory.new(bytes: 40)
    20.times { |i| memory.keep(reply(i.to_s), [i]*4, answer: true) }
    assert_equal 2, memory.size
    memory.keep(reply('huge'), [1]*100, answer: true)
    assert_equal 0, memory.size
    # The bytes of those that left, and of one kept twice, count no more.
    2.times { memory.keep(reply('z'), [1]*8, answer: true) }
    assert_equal 1, memory.size
  end
end
