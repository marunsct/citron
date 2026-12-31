require 'minitest/autorun'
require_relative '../lib/citron/dashboard'
require_relative 'support/dashboard_demo'

# The numbers behind the dashboard: Citron::Dashboard over made-up records, and
# the /stats endpoints of a whole server.
class DashboardTest < Minitest::Test
  Dashboard = Citron::Dashboard
  Requests, Usage, Timeline = Dashboard::Requests, Dashboard::Usage, Dashboard::Timeline
  T = 1_800_000_000.0

  def snapshot(t, up, **fields)
    {'t' => T+t, 'uptime_s' => up, 'slots' => 8, 'busy' => 0, 'queued' => 0, 'gpus' => [{'label' => 'GPU 1', 'slots' => 4, 'state' => 'ready'}, {'label' => 'GPU 2', 'slots' => 4, 'state' => 'ready'}],
     'slot_seconds' => [4.0*up]*2, 'busy_slot_seconds' => [0.0, 0.0], 'full_seconds' => [0.0, 0.0], 'all_full_seconds' => 0.0, 'queue_seconds' => 0.0,
     **fields.transform_keys(&:to_s)}
  end

  def record(**fields)
    {'v' => 2, 't' => T, 'type' => 'request', 'status' => 'ok', 'prefill_ms' => 100, 'decode_ms' => 1000, 'duration_ms' => 1200, 'prompt_tokens' => 1000, 'cached_tokens' => 900,
     'prefill_tokens' => 100, 'generated_tokens' => 100, **fields.transform_keys(&:to_s)}
  end

  # --- how full the slots were

  def test_the_difference_of_two_snapshots_is_what_happened_between_them
    list = [snapshot(0, 600, busy_slot_seconds: [1000.0, 10.0], refusals: {'queue_full' => 5}, rows: [{'1' => 5}, {}]),
            snapshot(60, 660, busy_slot_seconds: [1240.0, 130.0], full_seconds: [60.0, 0.0], refusals: {'queue_full' => 7, 'loop_busy' => 1}, evictions: {'bytes' => 3},
                              rows: [{'1' => 5, '3' => 100}, {}], gpu_phase_seconds: [{'busy' => 59.0, 'prefill' => 20.0}, {'busy' => 0.0}])]
    sum = Usage.totals(list, T-30)
    assert_equal [60.0, {'queue_full' => 2, 'loop_busy' => 1}, {'bytes' => 3}], sum.values_at(:seconds, :refusals, :evictions)
    assert_equal [240.0, 240.0, 60.0, {3 => 100}], sum[:gpus]['GPU 1'].values_at(:slot_seconds, :busy_slot_seconds, :full_seconds, :rows)
    assert_equal({'busy' => 59.0, 'prefill' => 20.0}, sum[:gpus]['GPU 1'][:phases])
    assert_equal 120.0, sum[:gpus]['GPU 2'][:busy_slot_seconds]
  end

  def test_a_restart_begins_to_count_again
    list = [snapshot(0, 5000, busy_slot_seconds: [9000.0, 0.0]), snapshot(60, 5060, busy_slot_seconds: [9100.0, 0.0]),
            snapshot(200, 60, busy_slot_seconds: [40.0, 0.0]), snapshot(260, 120, busy_slot_seconds: [90.0, 0.0])]
    sum = Usage.totals(list, T-10)
    assert_equal [60.0+120.0, 100.0+90.0], [sum[:seconds], sum[:gpus]['GPU 1'][:busy_slot_seconds]]
    # A process that started before the window: only what it did since.
    assert_equal 0.0, Usage.totals([snapshot(0, 5000, busy_slot_seconds: [9000.0, 0.0])], T-10)[:seconds]
    # Snapshots of an older server have no counters.
    assert_equal 0.0, Usage.totals([{'t' => T, 'busy' => 3}], T-10)[:seconds]
  end

  def test_slots_in_use_are_known_between_the_snapshots_too
    list = [snapshot(0, 600, busy_slot_seconds: [100.0, 0.0]), snapshot(60, 660, busy_slot_seconds: [220.0, 60.0], queue_seconds: 30.0)]
    # Fifteen seconds each, as in a window of 15 minutes.
    series = Dashboard.series([], list, T-840, T+60)
    assert_equal [3.0]*4, series[:busy_slots].last(4)
    assert_equal [0.5]*4, series[:queued].last(4)
    # A sample stands for the minute before it.
    sampled = Dashboard.series([], [{'t' => T+60, 'busy' => 2, 'queued' => 1}], T-840, T+60)
    assert_equal [[nil], [2.0]*4], [sampled[:busy_slots][-5, 1], sampled[:busy_slots].last(4)]
  end

  def test_running_requests_count_in_the_charts
    live = [{decode_ms: 30_000, generated: 3000, prefill_ms: 10_000, processed: 60_000, cached_tokens: 20_000}]
    # The last bucket has run for 15 of its 60 seconds.
    series = Dashboard.series([], [], T-3600+45, T+45, now: T, live: live)
    assert_equal [100.0, 25.0], series[:generated_per_second].values_at(-1, -2)
    assert_in_delta 40_000/60.0, series[:prefill_per_second][-2], 0.1
    assert_equal 0, series[:requests].sum
  end

  # --- what the requests say

  def test_the_terms_of_a_request_add_up
    r = record(parse_ms: 10, queue_ms: 50, lost_ms: 20, move_ms: 1, gpu_wait_ms: 9, setup_ms: 30, prefill_ms: 100, prefill_own_ms: 60.5, decode_ms: 1000, decode_own_ms: 700, tail_ms: 5)
    assert_equal [10, 30, 20, 1, 9, 30, 60.5, 39.5, 700, 300, 5], Requests.terms(r)
    assert_nil Requests.terms({'prefill_ms' => 5}), 'an old record'
    assert_nil Requests.terms({'v' => 2, 'status' => 'refused'})
    share = Requests.time_share(Requests.all_terms([r, r.dup, {'status' => 'refused'}]))
    assert_equal Requests::TERMS, share.keys
    assert_in_delta 1.0, share.values.sum, 0.001
    assert_nil Requests.time_share({})
  end

  def test_slow_first_tokens_tell_what_they_waited_for
    quick = Array.new(95) { record(ttft_ms: 110, gpu_wait_ms: 10) }
    slow = Array.new(5) { |i| record(ttft_ms: 9000+i, gpu_wait_ms: 3000, prefill_ms: 6000, prefill_own_ms: 1500) }
    found = Requests.slow_first_tokens(quick+slow, Requests.all_terms(quick+slow))
    assert_equal [9000, 5], found.values_at(:ttft_ms, :requests)
    assert_in_delta 7500/9000.0, found[:share].values_at('gpu_wait', 'prefill_blocked').sum, 0.001
    assert_nil Requests.slow_first_tokens(slow, Requests.all_terms(slow))
  end

  def test_misses_are_grouped_by_what_changed_where
    list = [record(cache_cause: 'none', cache_reason: 'hit'), record(cache_reason: 'hit'),
            record(cache_cause: 'tools_changed', cache_lost_tokens: 700, cache_part: {'role' => 'tools', 'index' => 0}, key: 'a'),
            record(cache_cause: 'tools_changed', cache_lost_tokens: 300, cache_part: {'role' => 'tools', 'index' => 0}, key: 'b'),
            record(cache_cause: 'evicted', cache_lost_tokens: 5000, key: 'a'), record(cache_reason: 'diverged')]
    rows = Requests.misses(list)
    assert_equal ['evicted', 'tools_changed', nil], rows.map { |r| r[:cause] }
    assert_equal({cause: 'tools_changed', role: 'tools', requests: 2, lost_tokens: 1000, prefill_tokens: 200, keys: %w[a b], key_count: 2}, rows[1])
    # Records of older servers count by their reason, and nobody knows what was lost.
    assert_equal({reason: 'diverged', requests: 1, prefill_tokens: 100, keys: [], key_count: 0}, rows[2])
  end

  def test_conversations_by_key_and_by_label
    list = [record(key: 'a', label: 'run-1', cache_cause: 'evicted', cache_lost_tokens: 50, ttft_ms: 100, prefill_own_ms: 50, finish_reason: 'length', reasoning_tokens: 40),
            record(key: 'b', label: 'run-1', ttft_ms: 300), record(key: 'b', status: 'cancelled'), record]
    rows, count = Requests.groups(list, 'key', Requests.all_terms(list))
    assert_equal [2, %w[a b]], [count, rows.map { |r| r[:key] }]
    assert_equal({key: 'a', label: ['run-1'], requests: 1, failed: 0, last: T, prompt_tokens: 1000, hit_rate: 0.9, lost_tokens: 50, cause: 'evicted', ttft_ms: {p50: 100.0, p95: 100.0},
                  blocked_share: (50/1100.0).round(4), generated_tokens: 100, reasoning_share: 0.4, length_caps: 1}, rows[0])
    assert_equal [2, 1], rows[1].values_at(:requests, :failed)
    assert_equal [['run-1', 2, %w[a b]]], Requests.groups(list, 'label', Requests.all_terms(list)).first.map { |r| r.values_at(:label, :requests, :key) }
  end

  def test_first_tokens_go_by_the_mark_where_there_is_one
    s = Dashboard.summary([record(queue_ms: 5, ttft_ms: 900.4), {'status' => 'ok', 'queue_ms' => 5, 'prefill_ms' => 95, 'duration_ms' => 500}], 60)
    assert_equal [100.0, 900.4], s[:first_token_ms].values_at(:p10, :max)
  end

  # --- the timeline

  def test_blocks_lie_where_their_slots_were_held
    r = record(id: 'x', arrived: T-20, gpu: 'GPU 1', slot: 2, parse_ms: 500, queue_ms: 1500, move_ms: 200, gpu_wait_ms: 800, setup_ms: 1000, prefill_ms: 4000, decode_ms: 8000, tail_ms: 100,
               stalls: [[2000.0, 700.0, 'prefill']])
    waited = record(id: 'y', status: 'cancelled', arrived: T-19.5, parse_ms: 0, queue_ms: 1000, prefill_ms: 0, decode_ms: 0)
    line = Timeline.build(T, 60, [r, waited, record(status: 'refused', prefill_ms: nil)], [['GPU 1', 4], ['GPU 2', 4]])
    assert_equal 8, line[:lanes].size
    block = line[:lanes][2][:blocks].first
    assert_equal ['x', [42.0, 43.0, 44.0, 48.0, 56.0, 56.1], [[50.0, 0.7, 'prefill']]], block.values_at(:id, :t, :stalls)
    # One waited from 40.5 to 42, the other from 40.5 to 41.5.
    assert_equal [[40.5, 2], [41.5, 1], [42.0, 0]], line[:queue]
    assert_equal 7, line[:lanes].count { |lane| lane[:blocks].empty? }
    # A slot that this server does not have any more.
    assert_equal ['GPU 3', 1], Timeline.build(T, 60, [r.merge('gpu' => 'GPU 3', 'slot' => 1)], [['GPU 1', 1]])[:lanes].last.values_at(:gpu, :slot)
  end

  # --- answers that are kept

  def test_large_windows_are_added_up_once_in_a_while
    now, work, cost, asked = 0.0, 0.0, 0.0, 0
    cache = Dashboard::Cache.new(clock: -> { now }, work: -> { work += cost })
    ask = ->(minutes, requests) { cache.fetch(:window, minutes) { [asked += 1, requests] } }
    assert_equal [1, 2], [ask.(60, 200), ask.(60, 201)], 'a small one is always new'
    assert_equal 2, ask.(60, 201)
    now = 29.9
    assert_equal 2, ask.(60, 201)
    now = 30.1
    assert_equal 3, ask.(60, 201)
    assert_equal 4, ask.(1440, 9000)
    now = 700.0
    assert_equal 4, ask.(1440, 9000)
    20.times { |i| ask.(100+i, 1000) }
    assert_equal 25, ask.(1440, 9000), 'odd windows do not pile up'
    # One that takes a tenth of a second is good for 200.
    cost = 0.1
    assert_equal 26, ask.(15, 900)
    now += 199
    assert_equal 26, ask.(15, 900)
    now += 2
    assert_equal 27, ask.(15, 900)
    assert_equal 0, Thread.current.priority
  end

  # A sum that fails costs as much as one that does not.
  def test_an_answer_that_fails_is_not_tried_again_at_once
    now, asked, broken = 0.0, 0, false
    cache = Dashboard::Cache.new(clock: -> { now }, work: -> { 0.0 })
    ask = -> { cache.fetch(:window, 60) { (asked += 1) && broken ? raise('out of order') : ["answer #{asked}", 1000] } }
    broken = true
    2.times { assert_raises(RuntimeError) { ask.() } }
    broken = false
    assert_equal 'answer 3', ask.()
    broken, now = true, 31.0
    _, said = capture_io { 3.times { assert_equal 'answer 3', ask.() } }
    assert_equal [4, 1], [asked, said.scan(/out of order/).size]
    now += Dashboard::Cache::RETRY_SECONDS
    broken = false
    assert_equal 'answer 5', ask.()
    assert_equal 0, Thread.current.priority
  end
end

class StatsEndpointsTest < Minitest::Test
  def with(**options)
    demo = DashboardDemo.new(traffic: false, hours: 3, **options)
    yield demo.rig, demo.app, demo
  ensure
    demo&.close
  end

  def ask(rig, key, tokens: 5, words: 50, **body)
    DemoEngine.lengths[key] = tokens
    rig.post('/v1/chat/completions', {messages: [{role: 'user', content: ' word'*words}], prompt_cache_key: key, **body})
  end

  # With a slot kept for urgent requests, others wait while it is free.
  def test_priorities_and_reserved_slots
    with(history: false, parallel: 1, context_size: 170_000, reserve_slots: 1) do |rig, app|
      asked = {nil => 300, 'low' => 5, 'high' => 5}.map do |priority, tokens|
        Thread.new { ask(rig, priority.to_s, tokens: tokens, **(priority ? {citron: {priority: priority}} : {})) }.tap do
          rig.wait_until { rig.get('/stats/now').json['live'].size == {nil => 1, 'low' => 2}.fetch(priority, 2) } unless priority == 'high'
        end
      end
      now = rig.get('/stats/now').json
      assert_equal 1, now['queue']['reserved']
      assert_equal 'queued', now['live'].find { |r| r['priority'] == 'low' }['phase']
      refute now['live'].find { |r| r['phase'] != 'queued' && r['priority'].nil? }.nil?
      asked.each(&:value)
      rows = rig.get('/stats/requests').json
      assert_equal %w[high low normal], rows.map { |r| r['priority'] || 'normal' }.sort
      assert_equal 'high', rows.first['priority'], 'it did not wait for the others'
      assert_equal 'low', rig.get("/stats/requests/#{rows.find { |r| r['priority'] == 'low' }['id']}").json['priority']
      window = rig.get('/stats/window').json
      assert_equal 1, window['saturation']['reserved']
      assert_operator window['saturation']['queue_seconds'], :>, 0
      assert_equal [1, 2], app.snapshot.values_at(:reserved_slots, :slots)
    end
    with(history: false) { |rig, app| assert_nil rig.get('/stats/now').json['queue']['reserved'] || app.snapshot[:reserved_slots] }
  end

  def test_now_has_every_slot_and_what_it_holds
    with(history: false) do |rig, app|
      assert_equal 200, ask(rig, 'one', user: 'run-1').code
      rest = Thread.new { ask(rig, 'two', tokens: 400, user: '<b>run</b>') }
      now = nil
      rig.wait_until { (now = rig.get('/stats/now').json)['live'].any? { |r| r['phase'] == 'decode' } }
      assert_equal ['ok', 1, 'open', {'waiting' => 0, 'depth' => 6}], now.values_at('health', 'logged', 'admin', 'queue')
      live = now['live'].first
      assert_equal ['decode', '<b>run</b>'], live.values_at('phase', 'label')
      gpu = now['gpus'].find { |g| g['label'] == live['gpu'] }
      assert_equal [1, 4, 170_000], gpu.values_at('busy', 'slots', 'n_ctx')
      slot = gpu['slot_list'][live['slot']]
      assert_equal [true, live['id'], live['key'], live['processed']+live['generated']], slot.values_at('busy', 'request', 'key', 'tokens')
      kept = now['gpus'].flat_map { |g| g['slot_list'] }.find { |s| !s['busy'] && s['tokens'] }
      assert_equal Digest::SHA256.hexdigest('one')[0, 8], kept['key']
      assert_equal [16, 4], now['gpus'].map { |g| g['hw']['link_width'] }
      assert_operator now['last_minute']['generated_per_second'], :>, 0
      # /slots says the same.
      slots = rig.get('/slots').json
      assert_equal [live['id']], slots.filter_map { |s| s['request'] if s['is_processing'] }
      assert_equal 8, slots.size
      rest.value
      assert_equal 0, rig.get('/slots').json.count { |s| s['is_processing'] }
      refute rig.get('/slots').json.any? { |s| s.key?('request') }
    end
  end

  # While requests wait for the GPU they hold a slot that has no number yet.
  def test_slots_counts_requests_that_have_not_started
    with(history: false) do |rig, app|
      app.stub(:live_requests, []) do
        scheduler = app.instance_variable_get(:@scheduler)
        done = Queue.new
        thread = Thread.new { scheduler.enqueue.run(choose: ->(_) { 1 }) { done.pop } }
        rig.wait_until { scheduler.active(1) == 1 }
        assert_equal [false]*4 + [true] + [false]*3, rig.get('/slots').json.map { |s| s['is_processing'] }
        done << true
        thread.join
      end
    end
  end

  def test_queue_peak_is_left_alone
    with(history: false) do |rig, app|
      app.instance_variable_get(:@scheduler).instance_variable_set(:@queue_peak, 5)
      %w[/stats/now /stats/window /stats /stats/timeline].each { |path| assert_equal 200, rig.get(path).code, path }
      assert_equal 5, rig.get('/stats/window').json['current']['queue_peak']
    end
  end

  def test_requests_come_after_one_and_by_filter
    with do |rig, app|
      all = app.request_log.records(type: 'request')
      last = all[-4]
      assert_equal all.last(3).map { |r| r['id'] }, rig.get("/stats/requests?after=#{last['id']}").json.map { |r| r['id'] }
      assert_equal [], rig.get("/stats/requests?after=#{all.last['id']}").json
      assert_equal [404, 'not_found'], rig.get('/stats/requests?after=gone').then { |r| [r.code, r.error['code']] }
      assert_equal 3, rig.get('/stats/requests?limit=3').json.size
      refused = rig.get('/stats/requests?status=refused&limit=2').json
      assert_equal [['refused'], 2], [refused.map { |r| r['status'] }.uniq, refused.size]
      assert_equal ['length'], rig.get('/stats/requests?status=length&limit=5').json.map { |r| r['finish_reason'] }.uniq
      picked = rig.get("/stats/requests?key=#{last['label'].upcase}&gpu=#{last['gpu'].sub(' ', '+')}&min_ms=2000").json
      refute_empty picked
      assert picked.all? { |r| r['label'] == last['label'] && r['gpu'] == last['gpu'] && r['duration_ms'] >= 2000 }
      assert_equal ['evicted'], rig.get('/stats/requests?cause=evicted').json.map { |r| r['cache_cause'] }.uniq
      assert_equal 400, rig.get('/stats/requests?min_ms=x').code
      # One by its ID, or by the client's own name for it.
      assert_equal last, rig.get("/stats/requests/#{last['id']}").json
      ask = rig.post('/v1/chat/completions', {messages: [{role: 'user', content: 'Hi'}], max_tokens: 2}, 'X-Request-Id' => 'mine-1')
      assert_equal ask.json['id'], rig.get('/stats/requests/mine-1').json['id']
      assert_equal [404, 404, 405], [rig.get('/stats/requests/nobody').code, rig.get('/stats/nothing').code, rig.post('/stats/now', {}).code]
    end
  end

  def test_the_window_adds_up
    with do |rig, _|
      w = rig.get('/stats/window?minutes=60').json
      assert_equal [60, 3600], w.values_at('minutes', 'covered_seconds')
      assert_equal w['summary']['requests'], w['summary']['statuses'].values.sum
      # Its charts begin and end at whole minutes, so they may miss a few.
      assert_in_delta w['summary']['requests'] - w['summary']['statuses']['refused'].to_i, w['series']['requests'].sum, 60
      assert_equal 2, w['saturation']['gpus'].size
      assert w['saturation']['gpus'].all? { |g| g['busy_share'].between?(0.3, 1) && g['full_share'].between?(0, 1) && g['phases']['busy'] <= 1.0 }
      assert_equal w['summary']['statuses']['refused'].to_i, w['refused'].values.sum
      refute_empty w['advice']['items']
      %w[generated_per_second prefill_per_second busy_slots].each { |name| assert_equal 60, w['series'][name].compact.size, name }
      # Refused where the numbers make no sense.
      %w[/stats/window?minutes=0 /stats/window?minutes=x /stats/timeline?seconds=-1 /stats/timeline?seconds=x].each { |path| assert_equal 400, rig.get(path).code, path }
      # A window longer than the log is as long as the log.
      assert_equal 1440, rig.get('/stats/window?minutes=99999').json['minutes']
    end
  end

  # The sums of a large window are kept for a while. What says that something
  # is wrong is not.
  def test_what_is_wrong_shows_at_once
    with do |rig, app|
      get = -> { rig.get('/stats/window?minutes=60').json }
      before = get.()
      assert_operator before['summary']['requests'], :>, Citron::Dashboard::Cache::FEW
      scheduler = app.instance_variable_get(:@scheduler)
      holding = Array.new(8) { Thread.new { scheduler.enqueue.run(choose: ->(free) { free.first.first }) { sleep } } }
      rig.wait_until { scheduler.active == 8 }
      waiting = Array.new(6) { scheduler.enqueue }
      5.times { assert_equal 503, ask(rig, 'late').code }
      sleep 0.05
      after = get.()
      assert_equal before['at'], after['at'], 'the sums are the same'
      assert_operator after['now'], :>, before['now']
      assert_equal before['refused'].fetch('queue_full', 0)+5, after['refused']['queue_full']
      assert_equal before.dig('summary', 'statuses'), after.dig('summary', 'statuses')
      assert_operator after['saturation']['queue_seconds'], :>, before['saturation']['queue_seconds']
      assert_includes after['advice']['items'].map { |item| item['id'] }, 'full'
      app.send(:replicas).last.stub(:state, :drained) { assert_equal 'degraded', get.()['health'] }
      waiting.each(&:cancel)
      holding.each(&:kill).each(&:join)
      # Only what the page shows.
      assert_empty after.keys & %w[day cards counted]
    end
  end

  # However it ended, and whatever the window.
  def test_the_largest_request_of_a_day_counts
    with(history: false) do |_, app|
      now = Time.now.to_f
      app.request_log.add(t: now-80_000, status: 'cancelled', prompt_tokens: 70_000, generated_tokens: 900)
      app.request_log.add(t: now-60, status: 'ok', prompt_tokens: 10_000, context_peak: 12_000)
      day = Citron::Dashboard.send(:day, app, now)
      assert_equal [2, 70_900, 80_000], day.values_at(:requests, :largest, :seconds)
      assert_nil Requests.largest([])
    end
  end
  Requests = Citron::Dashboard::Requests

  def test_long_timelines_are_kept
    with do |rig, _|
      get = ->(seconds) { rig.get("/stats/timeline?seconds=#{seconds}").json['to'] }
      assert_equal get.(3600), get.(3600)
      refute_equal get.(60), get.(60)
    end
  end

  def test_a_young_server_is_not_measured_by_the_whole_window
    with(history: false) do |rig, app|
      assert_equal 200, ask(rig, 'k', tokens: 100).code
      app.instance_variable_set(:@started_at, Time.now-10)
      assert_in_delta 100/10.0, rig.get('/stats/window').json['summary']['generated_per_second'], 2.5
    end
  end

  def test_the_token_is_asked_for_only_where_there_is_one
    with(history: false, admin_token: 'secret') { |rig, _| assert_equal 'token', rig.get('/stats/now').json['admin'] }
    with(history: false) do |rig, _|
      assert_nil rig.get('/stats/now', 'X-Forwarded-For' => '10.0.0.1').json['admin']
      # Asking what is allowed is no refused request.
      assert_equal 0, rig.get('/stats/now').json['last_hour']['refused']
    end
  end

  def test_the_sensors_are_in_the_metrics_and_the_snapshots
    with(history: false) do |rig, app|
      text = rig.get('/metrics').body
      assert_match(/^citron_gpu_temperature_celsius\{gpu="1",sensor="junction"\} \d+$/, text)
      assert_match(/^citron_gpu_power_watts\{gpu="2"\} \d+$/, text)
      assert_match(/^citron_gpu_vram_used_bytes\{gpu="2"\} \d+$/, text)
      assert_match(/^citron_gpu_link_width\{gpu="2"\} 4$/, text)
      assert_equal 2, app.snapshot[:hw].size
      # A server that cannot read them says nothing, not 0.
      app.instance_variable_set(:@hardware, [{}, {}])
      refute_match(/citron_gpu_temperature/, rig.get('/metrics').body)
    end
  end

  # An open page asks for one /stats/now a second and a window every ten.
  def test_the_page_costs_the_server_little
    with(scenario: 'empty') do |rig, app|
      DashboardHistory.new(Time.now.to_f-1).records.each { |record| app.request_log.add(record) }
      log = app.request_log
      assert_operator log.size, :>, 10_000
      entries = Array.new(8) do |i|
        timings = Citron::Timings.new
        timings.enqueued(timings.send(:clock))
        timings.granted(1.0)
        timings.slot = i % 4
        timings.start_prompt(60_000, 100_000)
        timings.finish_prompt
        timings.record_token
        {id: "chatcmpl-#{i.to_s*24}", key: format('%08x', i), label: 'run-1234/review', gpu: "GPU #{1+i/4}", effort: 'high', loop_passes: 1, timings: timings}
      end
      entries.each { |entry| app.send(:track, entry) }
      body = JSON.generate(app.stats_now(admin: 'open'))
      assert_operator body.bytesize, :<, 4096
      assert_operator cpu(50) { JSON.generate(app.stats_now(admin: 'open')) }, :<, 2.0 # About 0.3 ms on its own.
      # The first look at a window adds up its records, those for a while after
      # only tell the state of the moment.
      [60, 360, 1440].each do |minutes|
        once, again = Array.new(2) { cpu(1) { Citron::Dashboard.report(app, {'minutes' => minutes.to_s}) } }
        assert_operator again, :<, [once/4, 2].max, "#{minutes} minutes, #{once.round} ms at first"
      end
    end
  end

  # Milliseconds of this thread for one call.
  def cpu(times)
    started = Process.clock_gettime(Process::CLOCK_THREAD_CPUTIME_ID, :float_millisecond)
    times.times { yield }
    (Process.clock_gettime(Process::CLOCK_THREAD_CPUTIME_ID, :float_millisecond)-started)/times
  end
end
