require 'minitest/autorun'
require 'tmpdir'
require 'stringio'
require_relative '../lib/citron/request_log'
require_relative '../lib/citron/dashboard'

class RequestLogTest < Minitest::Test
  def setup
    @now = Time.utc(2026, 12, 19, 10, 30)
    @clock = -> { @now }
  end

  def test_keeps_records_for_the_retention_window_in_memory
    log = Citron::RequestLog.new(hours: 1, clock: @clock)
    log.add(id: 'a', prompt_tokens: 10)
    @now += 1800
    log.add(id: 'b')
    assert_equal %w[a b], log.records.map { |r| r['id'] }
    assert_equal 'request', log.records.first['type']
    @now += 1900
    log.add(id: 'c')
    assert_equal %w[b c], log.records.map { |r| r['id'] }
    assert_equal %w[c], log.records(since: @now.to_f - 10).map { |r| r['id'] }
  end

  def test_hourly_files_survive_a_restart_and_old_ones_are_deleted
    Dir.mktmpdir do |dir|
      log = Citron::RequestLog.new(dir, hours: 24, clock: @clock)
      log.add(id: 'a')
      log.add(type: 'snapshot', busy: 2)
      @now += 3600
      log.add(id: 'b')
      log.close
      assert_equal %w[requests-20261219-10.jsonl requests-20261219-11.jsonl], Dir.children(dir).sort
      assert_equal 2, File.readlines(File.join(dir, 'requests-20261219-10.jsonl')).size

      reopened = Citron::RequestLog.new(dir, hours: 24, clock: @clock)
      assert_equal %w[a b], reopened.records(type: 'request').map { |r| r['id'] }
      assert_equal [2], reopened.records(type: 'snapshot').map { |r| r['busy'] }
      reopened.close

      @now += 24 * 3600
      later = Citron::RequestLog.new(dir, hours: 24, clock: @clock)
      assert_equal %w[requests-20261219-11.jsonl], Dir.children(dir)
      assert_equal %w[b], later.records.map { |r| r['id'] }
      later.close
    end
  end

  def test_tee_copies_the_server_log_to_hourly_files
    Dir.mktmpdir do |dir|
      log = Citron::RequestLog.new(dir, clock: @clock)
      out = StringIO.new
      tee = log.tee(out)
      tee.write("citron: one\n")
      tee.puts 'two'
      assert_equal "citron: one\ntwo\n", out.string
      log.close
      assert_equal "citron: one\ntwo\n", File.read(File.join(dir, 'server-20261219-10.log'))
    end
  end

  def test_without_a_directory_tee_is_the_stream_itself
    out = StringIO.new
    assert_same out, Citron::RequestLog.new.tee(out)
  end

  def test_summary_and_series_spread_tokens_over_their_time
    t = 1_000_000.0
    requests = [
      {'t' => t + 600, 'status' => 'ok', 'prompt_tokens' => 1000, 'cached_tokens' => 800, 'prefill_tokens' => 200,
       'prefill_ms' => 100, 'generated_tokens' => 1201, 'decode_ms' => 600_000, 'decode_per_second' => 2.0,
       'queue_ms' => 5, 'duration_ms' => 600_100, 'cache_reason' => 'diverged', 'cache_path' => 'live', 'finish_reason' => 'stop'},
      {'t' => t + 3000, 'status' => 'ok', 'prompt_tokens' => 500, 'cached_tokens' => 0, 'prefill_tokens' => 500,
       'prefill_ms' => 400, 'generated_tokens' => 11, 'decode_ms' => 100, 'decode_per_second' => 100.0,
       'queue_ms' => 0, 'duration_ms' => 500, 'cache_reason' => 'key_not_found', 'cache_path' => 'none', 'finish_reason' => 'length'},
      {'t' => t + 3500, 'status' => 'cancelled', 'prompt_tokens' => 50},
    ]
    s = Citron::Dashboard.summary(requests, 3600)
    assert_equal 3, s[:requests]
    assert_equal 2, s[:ok]
    assert_equal({'ok' => 2, 'cancelled' => 1}, s[:statuses])
    assert_in_delta 800.0 / 1500, s[:cache_hit_rate], 1e-4
    assert_in_delta 1000 * 700 / 500.0, s[:prefill_per_second], 0.1
    assert_equal 1212, s[:generated_tokens]
    assert_equal({'diverged' => 1, 'key_not_found' => 1}, s[:reasons])
    assert_equal 500, s[:reason_tokens]['key_not_found']

    series = Citron::Dashboard.series(requests, [{'t' => t + 30, 'busy' => 3, 'queued' => 1}], t, t + 3600)
    assert_equal 60, series[:requests].size
    assert_equal 3, series[:requests].sum
    # The first reply decoded for its whole 10 minutes: 2 tok/s in each of them.
    assert_equal [2.0] * 10, series[:generated_per_second][0, 10]
    assert_equal 3.0, series[:busy_slots][0]
    assert_nil series[:busy_slots][1]
    assert_in_delta 0.8, series[:cache_hit_rate][10], 1e-4
  end
end
