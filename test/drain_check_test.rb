require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'socket'
require 'tempfile'

# diagnostics/check-gpu-drain against the real server without a GPU.
class DrainCheckTest < Minitest::Test
  ROOT = File.expand_path('..', __dir__)

  # Its clients fill the last GPU, and the server sends whatever comes one at
  # a time to the other: the check has to get a conversation there all the
  # same. Their short requests must not push it out of the cache either.
  def test_a_conversation_lands_on_the_gpu_that_goes_and_is_kept
    out, status = check
    assert status.success?, out
    assert_equal 2, out.scan(/^round \d: drained/).size, out
    assert_match(/^OK: GPU 2 went and came back 2 times, and no request failed$/, out)
  end

  # With a limit by number they do, sooner or later, and the check says so.
  def test_a_conversation_that_the_cache_dropped_is_named
    out, status = check('--rounds', '8', '--', '--cache-sessions', '1')
    refute status.success?, out
    assert_match(/^FAILED: the conversation was read again \(evicted; dropped from the cache so far: \d+ for count\)/, out)
  end

  def check(*more)
    port = TCPServer.open('127.0.0.1', 0) { |socket| socket.addr[1] }
    Tempfile.create('citron') do |citron|
      citron.write("#!/bin/sh\nexec '#{RbConfig.ruby}' '#{ROOT}/test/support/run_drain_server.rb' \"$@\"\n")
      citron.chmod(0o755)
      citron.close
      Open3.capture2e(RbConfig.ruby, "#{ROOT}/diagnostics/check-gpu-drain", '--gpus', '1,2', '--rounds', '2', '--timeout', '15', '--no-vram',
                      '--port', port.to_s, '--citron', citron.path, 'model.gguf', *more)
    end
  end
end
