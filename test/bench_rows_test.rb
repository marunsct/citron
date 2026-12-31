require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'socket'
require 'tempfile'

# diagnostics/bench-rows-long-context against the real server without a GPU
# (support/run_bench_server.rb): how large it makes prompts and slots, and that
# it cannot mistake refusals for measurements.
class BenchRowsTest < Minitest::Test
  TOOL = File.expand_path('../diagnostics/bench-rows-long-context', __dir__)
  SERVER = File.expand_path('support/run_bench_server.rb', __dir__)
  CONTEXT = 6000

  def bench(env = {})
    port = TCPServer.open('127.0.0.1', 0) { |socket| socket.addr[1] }
    Tempfile.create('citron') do |citron|
      citron.write("#!/bin/sh\nexec '#{RbConfig.ruby}' '#{SERVER}' \"$@\"\n")
      citron.chmod(0o755)
      citron.close
      out, status = Open3.capture2e({'CITRON' => citron.path, **env}, RbConfig.ruby, TOOL, '--rows', '1,3', '--context', CONTEXT.to_s, '--decode', '40', '--port', port.to_s, 'model.gguf')
      File.delete(out[/^server log: (.*)$/, 1])
      [out, status]
    end
  end

  # benchmark.md takes fewer characters per token than prose does.
  def test_prompts_have_the_tokens_asked_for_and_fit_their_slots
    out, status = bench
    assert status.success?, out
    measured = out.scan(/^\| (\d+) \| (\d+) \| [\d.]+ \| \d+ \| (\d+) \|/).map { |row| row.map(&:to_i) }
    assert_equal [1, 3], measured.map(&:first)
    measured.each do |_, prompt, rate|
      assert_in_delta CONTEXT, prompt, 128
      assert_operator rate, :>, 0
    end
  end

  def test_slots_that_are_too_small_are_an_error
    out, status = bench('SMALLER' => '500')
    refute status.success?
    assert_match(/^FAILED: a slot holds \d+ tokens, the requests need \d+$/, out)
  end

  def test_a_refused_request_is_an_error
    out, status = bench('SMALLER' => '500', 'CONTEXT_SIZE_SAID' => '1')
    refute status.success?
    assert_match(/^FAILED: a request was answered 400: .*context_length_exceeded/, out)
    refute_match(/^\| \d/, out)
  end

  def test_a_request_that_fails_midway_is_an_error
    out, status = bench('FAIL' => '3')
    refute status.success?
    assert_match(/^FAILED: a request failed: .*/, out)
    assert_equal 1, out.scan(/^\| \d/).size
  end
end
