require 'minitest/autorun'
require_relative '../lib/citron/advice'
require_relative '../lib/citron/cache_miss'
require_relative '../lib/citron/options'
require_relative '../lib/citron/presets'

class AdviceTest < Minitest::Test
  Advice = Citron::Advice

  # A day whose largest request held so many tokens.
  def day(largest, **changes) = {seconds: 86_000, ran: 80_000, requests: 5000, largest: largest, **changes}

  # A window in which everything is as it should be.
  def window(**changes)
    gpu = {gpu: 'GPU 1', slots: 4, n_ctx: 170_000, requests: 100, full_share: 0.1, busy_share: 0.7, rows_mean: 2.6, decode_per_second: 90.0}
    {summary: {ok: 200, prompt_tokens: 1_000_000, queue_ms: {p95: 40.0}, finish_reasons: {'stop' => 200}, budget_ends: 0, draft_acceptance: 0.5, draft_tokens: 50_000},
     saturation: {gpus: [gpu, gpu.merge(gpu: 'GPU 2')], busy_share: 0.7, queue_seconds: 60.0}, refused: {}, evictions: {}, misses: [], contexts: {p99: 60_000, max: 160_000}, day: day(160_000),
     slow_first_tokens: {ttft_ms: 5000, share: {'gpu_wait' => 0.05, 'prefill_blocked' => 0.1}}, memory: {store_limit_bytes: 20*1024**3, host_available_bytes: 8*1024**3, host_floor_bytes: 4*1024**3},
     hardware: [{gpu: 'GPU 1', temp_c: {'junction' => 80}, temp_crit_c: {'junction' => 110}}, {gpu: 'GPU 2'}], minutes: 60, covered_seconds: 3600, health: 'ok'}
      .merge(changes) { |_, old, new| old.is_a?(Hash) && new.is_a?(Hash) ? old.merge(new) : new }
  end

  def advice(settings = {'queue-depth' => 8}, **changes)
    Advice.for(window(**changes), settings)[:items].each do |item|
      assert_equal %i[id level title text try].sort, item.keys.sort
      # What it names has to exist.
      item[:try].scan(/--([a-z-]+)/).flatten.each { |name| assert Citron::Options::BY_NAME.key?(name) || name == 'print-config', "--#{name}" }
      item[:try].scan(/--preset ([a-z0-9-]+)/).flatten.each { |name| assert_includes Citron::Presets::BUILT_IN, name }
      refute_match(/  | \.|\bnil\b|NaN/, item[:text]+item[:try])
    end
  end

  def only(id, settings = {'queue-depth' => 8}, **changes)
    items = advice(settings, **changes)
    assert_equal [id], items.map { |item| item[:id] }
    items.first
  end

  def gpus(*changes) = window[:saturation][:gpus].zip(changes).map { |gpu, change| gpu.merge(change || {}) }

  def test_nothing_to_say
    assert_empty advice
    assert_equal({requests: 200, needed: 50, items: []}, Advice.for(window))
  end

  def test_a_few_requests_say_nothing
    few = {draft_acceptance: 0.1, finish_reasons: {'length' => 40}, queue_ms: {p95: 9000.0}}
    assert_equal({requests: 49, needed: 50, items: []}, Advice.for(window(summary: {ok: 49, **few}, saturation: {gpus: gpus({full_share: 0.9})})))
    refute_empty Advice.for(window(summary: {ok: 50, **few}))[:items]
  end

  # A server that refuses everything finishes nothing.
  def test_what_needs_no_finished_requests
    none = {summary: {ok: 0, prompt_tokens: 0, queue_ms: nil, finish_reasons: {}}}
    assert_equal :full, only(:full, **none, refused: {'queue_full' => 9})[:id]
    assert_equal :hot, only(:hot, **none, hardware: [{gpu: 'GPU 1', temp_c: {'junction' => 106}, temp_crit_c: {'junction' => 110}}])[:id]
  end

  def test_full
    item = only(:full, summary: {queue_ms: {p95: 2500.0}}, saturation: {gpus: gpus({full_share: 0.42})})
    assert_equal 'warn', item[:level]
    assert_match(/42% of the time.*2\.5 s/, item[:text])
    # The largest request here is too long for more slots, and nothing was refused.
    assert_match(/held 160K tokens\. Send fewer/, item[:try])
    refute_match(/preset|queue-depth/, item[:try])
    refused = only(:full, refused: {'queue_full' => 1})
    assert_match(/1 request was refused/, refused[:text])
    assert_match(/--queue-depth to 16 /, refused[:try])
    # Full for a while, but nobody waited; or a wait without full slots.
    assert_empty advice(saturation: {gpus: gpus({full_share: 0.6})})
    assert_empty advice(summary: {queue_ms: {p95: 5000.0}})
    # Foreign requests do not make a server too small.
    assert_empty advice(refused: {'unauthorized' => 50, 'invalid_request' => 3})
    assert_match(/--loop-queue/, only(:full, refused: {'loop_busy' => 2})[:try])
  end

  # Smaller slots would refuse what does not fit, so the largest request counts,
  # and it takes a day to know it.
  def test_no_preset_that_would_have_refused_a_request
    try = ->(held, slots: 4) { only(:full, refused: {'queue_full' => 1}, day: held, saturation: {gpus: gpus({slots: slots})})[:try] }
    assert_match(/--preset agents-16 .*8 slots of 85K.*estimated, not measured on your cards.*held 60K tokens/, try.call(day(60_000)))
    assert_match(/--preset agents-12 .*6 slots of 113K/, try.call(day(75_000)), 'close to a slot is too close')
    refute_match(/preset/, try.call(day(100_000)))
    # What nearly all of them held says nothing.
    refute_match(/preset/, only(:full, refused: {'queue_full' => 1}, contexts: {p99: 20_000, max: 90_000})[:try])
    [{seconds: 9000}, {ran: 3000}, {requests: 49}, {largest: nil}].each { |change| assert_match(/takes a day/, try.call(day(60_000, **change))) }
    assert_match(/takes a day/, try.call(nil))
    assert_match(/agents-16/, try.call(day(60_000), slots: 6))
    refute_match(/preset|shorter/, try.call(day(60_000), slots: 8))
    # Every size the presets give is one that they have.
    Advice::ROOMIER.each { |name, (slots, tokens)| assert_equal "#{slots}x#{tokens}", Citron::Presets::BUILT_IN[name].options['slots'] }
  end

  # No GPU, or too short slots: more and smaller ones would make it worse.
  def test_requests_that_no_gpu_could_take
    item = only(:unserved, refused: {'unavailable' => 7}, day: day(60_000))
    assert_match(/^7 requests were refused/, item[:text])
    refute_match(/--/, item[:try])
    items = advice(refused: {'unavailable' => 7, 'queue_full' => 2}, day: day(60_000))
    assert_equal %i[unserved full], items.map { |i| i[:id] }
    assert_match(/2 requests were refused because/, items.last[:text])
  end

  # A slot that is kept for urgent requests is free while others wait.
  def test_full_but_for_the_slots_that_are_reserved
    waited = {summary: {queue_ms: {p95: 5000.0}}}
    item = only(:full, **waited, saturation: {reserved: 1, queue_mean: 0.8})
    assert_match(/0\.8 requests waited on average, while 1 slot was kept for high priority/, item[:text])
    assert_empty advice(**waited, saturation: {reserved: 1, queue_mean: 0.2, gpus: gpus({full_share: 0.6})})
    assert_empty advice(saturation: {reserved: 1, queue_mean: 0.8})
  end

  def test_sharing
    item = only(:sharing, slow_first_tokens: {share: {'gpu_wait' => 0.3, 'prefill_blocked' => 0.2}})
    assert_match(/5\.0 s and more\), 50%/, item[:text])
    assert_match(/--prefill-turn 4096/, item[:try])
    # Where it would change nothing, it is not named.
    [{'stable-prefill' => 2048}, {'stable-prefill' => true}, {'prefill-turn' => 4096}].each do |settings|
      refute_match(/--prefill-turn/, only(:sharing, settings, slow_first_tokens: {share: {'gpu_wait' => 0.3, 'prefill_blocked' => 0.2}})[:try])
    end
    assert_empty advice(slow_first_tokens: {ttft_ms: 700, share: {'gpu_wait' => 0.9, 'prefill_blocked' => 0.0}})
    assert_empty Advice.for(window.merge(slow_first_tokens: nil))[:items]
  end

  def test_cache
    miss = {cause: 'tools_changed', role: 'tools', requests: 9, lost_tokens: 60_000, keys: %w[aa bb], key_count: 5}
    item = only(:cache, misses: [miss])
    assert_equal ['The tool list changes between turns', '9 requests lost 60K cached tokens to this, 6.0% of all prompt tokens (in the tool list; conversations aa, bb and others).'.sub('6.0%', '6%')], item.values_at(:title, :text)
    assert_empty advice(misses: [miss.merge(lost_tokens: 40_000)])
    # Records of older servers know no cause.
    assert_empty advice(misses: [{reason: 'diverged', requests: 90, keys: [], key_count: 0}])
    (Citron::CacheMiss::CAUSES-%w[none evicted]).each { |cause| refute_nil only(:cache, misses: [miss.merge(cause: cause)])[:try], cause }
  end

  def test_evictions
    miss = {cause: 'evicted', requests: 11, lost_tokens: 500_000, keys: ['aa'], key_count: 1}
    assert_match(/--cache-sessions auto/, only(:evictions, misses: [miss], evictions: {'count' => 9, 'bytes' => 1})[:try])
    assert_match(/little memory.*/, only(:evictions, misses: [miss])[:text])
    assert_match(/--cache-disk DIR/, only(:evictions, misses: [miss])[:try])
    refute_match(/DIR/, only(:evictions, {'cache-disk' => '/var'}, misses: [miss])[:try])
    assert_match(/--cache-size-max 30720/, only(:evictions, misses: [miss], memory: {host_available_bytes: 24*1024**3})[:try])
    assert_empty advice(misses: [miss.merge(requests: 9)])
  end

  def test_length_caps
    assert_match(/5 replies \(2\.5%\)/, only(:length_caps, summary: {finish_reasons: {'length' => 5}})[:text])
    assert_empty advice(summary: {finish_reasons: {'length' => 4}})
    assert_empty advice(summary: {finish_reasons: {'length' => 9}, deadline_ends: 5})
    assert_equal 'info', only(:length_caps, summary: {budget_ends: 21})[:level]
    assert_empty advice(summary: {budget_ends: 20})
  end

  def test_drafts
    assert_match(/20%/, only(:drafts, summary: {draft_acceptance: 0.2})[:text])
    assert_empty advice(summary: {draft_acceptance: 0.2, draft_tokens: 9000})
    assert_empty advice(summary: {draft_acceptance: nil})
  end

  def test_cards_that_differ
    assert_equal 'GPU 2 decodes slower than GPU 1', only(:cards, saturation: {gpus: gpus(nil, {decode_per_second: 70.0})})[:title]
    # The slower one shares its steps among more requests.
    assert_empty advice(saturation: {gpus: gpus(nil, {decode_per_second: 70.0, rows_mean: 3.4})})
    assert_empty advice(saturation: {gpus: gpus(nil, {decode_per_second: 80.0})})
    assert_empty advice(saturation: {gpus: gpus(nil, {decode_per_second: 70.0, requests: 5})})
  end

  def test_a_hot_card
    assert_match(/GPU 1: junction at 106 °C of 110/, only(:hot, hardware: [{gpu: 'GPU 1', temp_c: {'edge' => 60, 'junction' => 106}, temp_crit_c: {'junction' => 110}}])[:text])
    assert_empty advice(hardware: [{gpu: 'GPU 1', temp_c: {'junction' => 106}}])
  end

  def test_slots_larger_than_any_request
    assert_match(/--preset agents-16.*estimated, not measured/, only(:small_contexts, day: day(60_000))[:try])
    assert_match(/--preset agents-12/, only(:small_contexts, day: day(70_000))[:try])
    # With slots of another size than the presets have.
    large = {saturation: {gpus: gpus({n_ctx: 250_000, slots: 3})}}
    assert_match(/--slots of 138K tokens or more.*estimated, not measured/, only(:small_contexts, day: day(110_000), **large)[:try])
    assert_empty advice(day: day(60_000, seconds: 9000))
    assert_empty advice(day: day(90_000))
    assert_empty advice(day: day(30_000), saturation: {gpus: gpus({slots: 8, n_ctx: 85_000}, {slots: 8, n_ctx: 85_000})})
  end

  def test_room_to_spare
    quiet = {busy_share: 0.2, queue_seconds: 0.2}
    assert_equal 'info', only(:idle, saturation: quiet)[:level]
    assert_empty advice(saturation: {busy_share: 0.2, queue_seconds: 9.0})
    assert_empty advice(saturation: {busy_share: nil, queue_seconds: 0.0})
    # Not while something is wrong.
    %w[degraded loading failed].each { |health| assert_empty advice(saturation: quiet, health: health) }
  end

  def test_what_is_lost_comes_before_what_is_good_to_know
    items = advice(summary: {draft_acceptance: 0.1, finish_reasons: {'length' => 50}}, saturation: {busy_share: 0.2, queue_seconds: 0.0}, refused: {'invalid_request' => 1})
    assert_equal %i[length_caps drafts idle], items.map { |item| item[:id] }
  end
end
