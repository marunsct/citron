require 'minitest/autorun'
require_relative '../lib/citron/profile'

class ProfileTest < Minitest::Test
  # Parking a conversation to change a slot's number of passes is cache work.
  def test_changing_passes_counts_as_cache_time
    phases = Citron::Profile.phases(10.0, {'turn/change passes'=>[1, 4.0], 'turn/prefill'=>[1, 5.0]})
    assert_equal [4.0, 5.0, 1.0], phases.values_at('cache', 'prefill', 'other')
  end

  def test_totals_are_kept_without_citron_profile_and_split_by_phase
    thread = Thread.new do
      Thread.current.name = 'citron-test-gpu'
      Citron::Profile.time('turn') do
        Citron::Profile.time('turn/prefill') { sleep 0.02 }
        Citron::Profile.time('turn/select session') { sleep 0.005 }
      end
      Citron::Profile.time('step') do
        Citron::Profile.time('step/rows 4') { sleep 0.01 }
      end
      Citron::Profile.time('step resumes') { Citron::Profile.time('draft/speculate') { sleep 0.01 } }
      Citron::Profile.report
      # A second busy period, still open when read.
      Citron::Profile.time('step') { Citron::Profile.time('step/alone') { sleep 0.005 } }
      sleep 0.2
    end
    sleep 0.1
    name, busy, sections = Citron::Profile.lifetime.find { |n,_,_| n == 'citron-test-gpu' }
    refute_nil name
    assert_operator busy, :>=, 50
    assert_equal 2, sections['step'][0]
    phases = Citron::Profile.phases(busy, sections)
    assert_in_delta 20, phases['prefill'], 15
    assert_in_delta 5, phases['cache'], 5
    assert_in_delta 10, phases['decode_batched'], 8
    assert_in_delta 15, phases['decode_alone'], 10
    assert_in_delta busy, phases.values.sum, 0.001
    text = Citron::Profile.prometheus
    assert_match(/^citron_gpu_busy_seconds_total\{thread="citron-test-gpu"\} \d/, text)
    assert_match(/^citron_gpu_phase_seconds_total\{thread="citron-test-gpu",phase="prefill"\} 0\.0[1-3]/, text)
    assert_match(/^citron_gpu_section_calls_total\{thread="citron-test-gpu",section="step\/rows 4"\} 1$/, text)
    thread.join
    # A thread that ended is no longer reported.
    assert_nil Citron::Profile.lifetime.find { |n,_,_| n == 'citron-test-gpu' }
  end
end
