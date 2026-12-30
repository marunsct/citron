require 'minitest/autorun'
require_relative '../lib/citron/metrics'
require_relative '../lib/citron/profile'
require_relative '../lib/citron/timings'

class MetricsTest < Minitest::Test
  def test_a_histogram_counts_each_value_in_every_bucket_above_it
    h = Citron::Histogram.new([1, 2.5, 5])
    [0.5, 1, 1.01, 5, 6].each { |v| h.add(v) }
    assert_equal [['_bucket', {le: 1}, 2], ['_bucket', {le: 2.5}, 3], ['_bucket', {le: 5}, 4], ['_bucket', {le: '+Inf'}, 5],
                  ['_sum', {}, 13.51], ['_count', {}, 5]], h.samples
    assert_raises(ArgumentError) { Citron::Histogram.new([1, 1]) }
  end

  def test_a_histogram_keeps_a_series_for_each_label
    assert_equal [0, 0, 0.0, 0], Citron::Histogram.new([1]).samples.map(&:last)
    h = Citron::Histogram.new([1], labelled: true)
    # A series without the label would end with the first value.
    assert_empty h.samples
    h.add(2, {path: 'live'})
    h.add(1, {path: 'none'})
    assert_equal [['_count', {path: 'live'}, 1], ['_count', {path: 'none'}, 1]], h.samples.select { |suffix, *| suffix == '_count' }
    assert_equal ['_bucket', {path: 'live', le: 1}, 0], h.samples.first
  end

  def test_label_values_are_escaped
    text = Citron::Metrics.text(:x, 'gauge', 'Help.', [[nil, {a: "q\"b\\s\nn"}, 1]])
    assert_equal "# HELP citron_x Help.\n# TYPE citron_x gauge\ncitron_x{a=\"q\\\"b\\\\s\\nn\"} 1\n", text
  end

  ACCOUNT = {duration_ms: 1000.0, parse_ms: 10.0, queue_ms: 200.0, lost_ms: 150.0, move_ms: 0.0, gpu_wait_ms: 40.0, setup_ms: 50.0, setup_path: 'pin',
             prefill_ms: 300.0, prefill_own_ms: 100.0, decode_ms: 390.0, decode_own_ms: 300.0, tail_ms: 10.0, ttft_ms: 600.0}.freeze

  def test_the_phases_of_a_request_add_up
    phases = Citron::Metrics.phases(ACCOUNT)
    assert_equal Citron::Metrics::PHASES, phases.keys
    assert_in_delta 1000, phases.values.sum
    assert_equal [50, 150, 200, 90], phases.values_at(:queue, :lost, :prefill_blocked, :decode_blocked)
    # Without a scheduler to measure, all of it counts as the request's own.
    assert_in_delta 1000, Citron::Metrics.phases(ACCOUNT.except(:prefill_own_ms, :decode_own_ms)).values.sum
  end

  def test_only_whole_replies_count_in_the_histograms
    metrics = Citron::Metrics.new
    metrics.request({status: 'ok', finish_reason: 'stop', prompt_tokens: 10, generated_tokens: 1, decode_per_second: 0.0}, ACCOUNT,
                    [[0, 300.0, 'prefill'], [500, 700.0, 'decode']])
    metrics.request({status: 'cancelled'}, ACCOUNT)
    metrics.refused
    text = metrics.prometheus
    ['requests_total{status="ok",finish_reason="stop"} 1', 'requests_total{status="cancelled",finish_reason="none"} 1',
     'requests_total{status="refused",finish_reason="none"} 1', 'request_duration_seconds_count 1', 'request_queue_seconds_sum 0.05',
     'request_setup_seconds_count{path="pin"} 1', 'request_decode_tokens_per_second_count 0', 'time_to_first_content_seconds_count 0',
     'decode_stall_seconds_bucket{cause="prefill",le="0.5"} 1', 'decode_stall_seconds_bucket{cause="decode",le="0.5"} 0',
     'request_phase_seconds_total{phase="lost"} 0.3'].each { |line| assert_includes text, "citron_#{line}\n" }
  end

  def test_rows_of_plain_steps_and_of_speculation_rounds
    sections = {'step/alone' => [5, 1.0], 'step/rows 2' => [7, 1.0], 'step/rows 2/draft features' => [7, 1.0], 'speculate 2x4' => [3, 1.0],
                'speculate 4x2' => [2, 1.0], 'speculate 4x2/verify' => [2, 1.0], 'step' => [15, 1.0], 'draft/speculate' => [9, 1.0]}
    assert_equal({1 => 5, 2 => 10, 4 => 2}, Citron::Profile.rows(sections))
  end
end
