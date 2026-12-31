require 'minitest/autorun'
require 'minitest/mock'
require_relative 'support/fake_gpu'
require_relative '../lib/citron/server'

# What the server does beside its requests, and that it ends with it.
class ServerCloseTest < Minitest::Test
  include FakeGpu

  Closer = Struct.new(:closed) do
    def close = self.closed = true
    def run(_, work) = work.call(nil, nil)
  end

  def server(cache, **parts)
    Citron::Server.allocate.tap do |server|
      {cache: cache, watch: Queue.new, slot_scheduler: Closer.new, request_log: Closer.new, vocab: nil, **parts}.each do |name, value|
        server.instance_variable_set("@#{name}", value)
      end
    end
  end

  # Memory that evictions freed goes back to the system.
  def test_the_memory_watcher_returns_freed_memory
    fake_cache do |cache, _|
      released = 0
      cache.memory.define_singleton_method(:release) { |*| released += 1 }
      watched = server(cache)
      _, err = capture_io do
        thread = Thread.new { watched.watch_memory(0.01) }
        sleep 0.005 until released >= 2 || !thread.alive?
        watched.instance_variable_get(:@watch).push(:close)
        assert thread.join(5)
      end
      assert_empty err
    end
  end

  def test_close_ends_the_watcher_and_the_request_log
    fake_cache do |cache, _|
      closing = server(cache)
      watcher = Thread.new { closing.watch_memory(0.01) }
      closing.instance_variable_set(:@watcher, watcher)
      Citron::Vocab.stub(:close, nil) { capture_io { closing.close } }
      refute_predicate watcher, :alive?
      assert closing.instance_variable_get(:@request_log).closed
    end
  end
end
