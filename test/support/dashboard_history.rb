require 'digest'

# A made-up day of a server with two GPUs of four slots each, as its request
# log would hold it: agents that work in runs, with misses, refusals, stalls
# and an hour at the end that is fuller than the rest. The same seed and end
# give the same day. For the dashboard's demo server and tests.
class DashboardHistory
  SLOTS, CONTEXT = 4, 170_000
  GPUS = ['GPU 1', 'GPU 2'].freeze
  Conversation = Struct.new(:label, :key, :size, :turns)
  # [weight, cause, reason, part of the prompt, whether all of it is lost]
  MISSES = [[34, 'reply_resent_differently', 'diverged', {role: 'assistant', tool: 'edit_file'}], [22, 'earlier_text_changed', 'diverged', {role: 'user'}],
            [14, 'tools_changed', 'tools_or_effort_changed', {index: 0, role: 'tools'}], [9, 'system_changed', 'diverged', {index: 1, role: 'system'}],
            [13, 'evicted', 'evicted', nil], [8, 'key_busy', 'key_busy', nil]].freeze

  attr_reader :requests, :snapshots

  # until_: the end, in epoch seconds. hours: how long before that it begins.
  def initialize(until_, hours: 24, seed: 7)
    @end, @from, @random = until_, until_-hours*3600, Random.new(seed)
    @runs, @talks = 40, Set.new.compare_by_identity
    @requests = GPUS.each_with_index.flat_map { |gpu, g| (0...SLOTS).flat_map { |slot| lane(gpu, g, slot) } }
    @requests += refusals
    @requests.sort_by! { |r| r[:t] }
    @snapshots = readings
  end

  def records = (@requests + @snapshots).sort_by { |r| r[:t] }

  private

  def rand(range) = @random.rand(range)
  def chance(share) = @random.rand < share

  # How busy the server is then: 0 at night, 1 in the last hour.
  def load_at(t)
    return 1.0 if t > @end-3600
    0.25 + 0.25*Math.sin((t-@from)/5400.0) + (((t-@from)/7200).to_i % 3 == 1 ? 0.35 : 0)
  end

  # Minutes in which more is asked for than there are slots.
  def crowded?(t) = load_at(t) > 0.5 && ((t-@from)/60).to_i % 14 < 3

  def conversation
    @runs += 1 if chance(0.12)
    stage = %w[plan code code code review test][rand(0..5)]
    label = "run-#{@runs}/#{stage}"
    Conversation.new(label, Digest::SHA256.hexdigest("#{label}#{rand(0..2)}")[0, 8], rand(14_000..48_000), rand(4..34))
  end

  def lane(gpu, g, slot)
    t, talk = @from + rand(0.0..90.0), conversation
    list = []
    while t < @end-1
      load = load_at(t)
      gap = crowded?(t) ? rand(0.0..0.6) : rand(1.0..9.0) + (load > 0.8 ? 0 : rand(0.0..300.0)*(1-load))
      queued = crowded?(t) && chance(0.7) ? rand(400.0..14_000.0) : rand(0.0..0.4)
      slot_at = t+gap
      record = request(talk, gpu, g, slot, slot_at, queued)
      break if record[:t] >= @end
      list << record
      t = record[:t]
      talk.turns -= 1
      talk = conversation if talk.turns.zero? || talk.size > 158_000
    end
    list
  end

  def request(talk, gpu, g, slot, slot_at, queued)
    grown = rand(300..4800)
    size = talk.size+grown
    first = @talks.add?(talk)
    miss = !first && chance(0.19) ? pick_miss : nil
    kept = first ? 0 : miss ? (miss[1] == 'evicted' ? 0 : (talk.size*rand(0.1..0.9)).to_i/2048*2048) : talk.size
    fresh = size-kept
    parse, gpu_wait, setup = rand(8.0..60.0), chance(0.3) ? rand(80.0..1900.0) : rand(0.2..14.0), kept.zero? ? rand(1.0..9.0) : rand(3.0..420.0)
    read = 60 + fresh/rand(4.1..4.7)
    read_blocked = chance(0.35) ? read*rand(0.1..1.1) : read*rand(0.0..0.08)
    status = chance(0.02) ? 'cancelled' : chance(0.006) ? 'error' : 'ok'
    tokens = status == 'ok' ? rand(90..700) + (chance(0.35) ? rand(500..2600) : 0) : rand(3..90)
    # A step takes longer the more requests share it; the second card is a little slower.
    rows = 1 + 2.2*load_at(slot_at)*rand(0.7..1.0)
    write = tokens*(8.1 + 0.75*rows)*(g == 1 ? 1.09 : 1.0)
    stalls = chance(0.22) && write > 1200 ? Array.new(rand(1..3)) { [rand(100.0..write-300).round(1), rand(300.0..1950.0).round(1), chance(0.8) ? 'prefill' : 'setup'] }.sort : []
    write_blocked = stalls.sum { |s| s[1] } + write*rand(0.01..0.05)
    tail = rand(2.0..40.0)
    lost = miss ? [talk.size-kept, 0].max : 0
    # What a request that found nothing resident had to wait for.
    before = parse + queued + gpu_wait + setup + read + read_blocked
    ended = slot_at + (gpu_wait + setup + read + read_blocked + write + write_blocked + tail)/1000
    reasoning = status == 'ok' ? (tokens*rand(0.2..0.8)).to_i : nil
    capped = status == 'ok' && chance(0.024)
    talk.size = size+tokens
    {t: ended.round(3), type: 'request', v: 2, arrived: (slot_at - (parse+queued)/1000).round(3), label: talk.label, id: "chatcmpl-#{@random.bytes(12).unpack1('H*')}",
     status: status, finish_reason: (status == 'ok' ? (capped ? 'length' : chance(0.75) ? 'tool_calls' : 'stop') : nil), gpu: gpu, slot: slot, key: talk.key,
     effort: talk.label.end_with?('plan') ? 'high' : 'low', stream: true, duration_ms: (before + write + write_blocked + tail).round, parse_ms: parse.round(1),
     tokenize_ms: (parse*0.7).round(1), queue_ms: queued.round, move_ms: 0.0, gpu_wait_ms: gpu_wait.round(1), setup_ms: setup.round(1), prompt_tokens: size,
     setup_path: kept.zero? ? 'none' : setup > 60 ? 'parked' : 'live', setup_bytes: (setup > 60 ? kept*17_000 : nil),
     cached_tokens: kept, prefill_tokens: fresh, prefill_ms: (read+read_blocked).round, prefill_own_ms: read.round(1), prefill_per_second: (1000*fresh/(read+read_blocked)).round(1),
     generated_tokens: tokens, reasoning_tokens: reasoning, budget_ended: (true if reasoning && chance(0.03)), decode_ms: (write+write_blocked).round, decode_own_ms: write.round(1),
     decode_per_second: (1000*(tokens-1)/(write+write_blocked)).round(1), tail_ms: tail.round(1), ttft_ms: before.round(1),
     ttfc_ms: (reasoning && (before + (write+write_blocked)*reasoning/tokens).round(1)), blocked_setup_ms: (write*0.004).round(1),
     blocked_prefill_ms: (read_blocked*0.8 + stalls.sum { |s| s[2] == 'prefill' ? s[1] : 0 }).round(1), blocked_decode_ms: (read_blocked*0.2 + write*0.01).round(1),
     stalls: (stalls unless stalls.empty?), stall_n: (stalls.size if stalls.any?), stalled_ms: (stalls.sum { |s| s[1] }.round(1) if stalls.any?),
     rows_mean: rows.round(2), context_peak: size+tokens, cache_path: kept.zero? ? 'none' : setup > 60 ? 'parked' : 'live',
     cache_reason: first ? 'key_not_found' : miss ? miss[2] : 'hit', cache_cause: first ? 'new_key' : miss ? miss[1] : 'none', cache_lost_tokens: lost,
     cache_diverged_at: (kept+rand(40..1900) if miss && miss[3]), cache_restored_at: (kept if miss && miss[3]), cache_part: (miss && miss[3] && part(miss[3], talk)),
     history_tokens: (size-grown unless first), draft_n: tokens*3, draft_accepted: (tokens*rand(0.9..1.5)).to_i, draft_batched_n: (tokens*0.8).to_i}.compact
  end

  def part(where, talk)
    of = 14 + (34-talk.turns)*3
    {index: rand(3..of-2), of: of}.merge(where)
  end

  def pick_miss
    at = @random.rand(MISSES.sum(&:first))
    MISSES.find { |weight, *| (at -= weight).negative? }
  end

  def refusals
    minutes = (@from.to_i/60..@end.to_i/60).map { |m| m*60.0 }.select { |t| t.between?(@from, @end-60) && crowded?(t) && load_at(t) > 0.55 && chance(0.3) }
    minutes.flat_map do |minute|
      Array.new(rand(1..3)) do
        talk = conversation
        {t: (minute+rand(0.0..59.0)).round(3), type: 'request', v: 2, id: "chatcmpl-#{@random.bytes(12).unpack1('H*')}", status: 'refused', refusal: 'queue_full', http: 503,
         stream: true, key: talk.key, label: talk.label, prompt_tokens: talk.size, parse_ms: rand(9..40)}
      end
    end
  end

  # The minute snapshots of a server process that ran for the whole day.
  def readings
    minutes = ((@end-@from)/60).floor
    busy, full, queue, all_full = Array.new(2) { Array.new(minutes, 0.0) }, Array.new(2) { Array.new(minutes, 0.0) }, Array.new(minutes, 0.0), Array.new(minutes, 0.0)
    held = Array.new(2) { Hash.new(0) }
    phases = Array.new(2) { Array.new(minutes) { Hash.new(0.0) } }
    refused = Array.new(minutes, 0)
    @requests.each do |r|
      at = ((r[:t]-@from)/60).floor.clamp(0, minutes-1)
      next refused[at] += 1 if r[:status] == 'refused'
      g, stop = GPUS.index(r[:gpu]), r[:t]-@from
      start = stop - (r[:duration_ms]-r[:parse_ms]-r[:queue_ms])/1000.0
      ([start, 0].max.floor...stop.ceil).each do |second|
        minute = second/60
        break if minute >= minutes
        busy[g][minute] += 1
        held[g][second] += 1
      end
      queue[at] += r[:queue_ms]/1000.0
      sum = phases[g][at]
      sum[:prefill] += r[:prefill_own_ms]/1000
      sum[:cache] += r[:setup_ms]/1000
      sum[:decode_batched] += r[:decode_own_ms]/1000/r[:rows_mean]
      sum[[r[:rows_mean].round, SLOTS].min] += r[:generated_tokens]/r[:rows_mean]
    end
    held.each_with_index { |seconds, g| seconds.each { |second, n| full[g][second/60] += 1 if n >= SLOTS && second/60 < minutes } }
    held.first.each { |second, n| all_full[second/60] += 1 if n >= SLOTS && held.last[second] >= SLOTS && second/60 < minutes }
    totals = {busy: [0.0]*2, full: [0.0]*2, queue: 0.0, all: 0.0, refused: 0, phases: Array.new(2) { Hash.new(0.0) }}
    dropped = 0
    Array.new(minutes) do |m|
      [0, 1].each do |g|
        # Rounded up to whole seconds, it may seem to be more than there is.
        totals[:busy][g] += [busy[g][m], SLOTS*60].min
        totals[:full][g] += [full[g][m], 60].min
        used = phases[g][m]
        spare = [60.0/[used.values_at(:prefill, :cache, :decode_batched).sum*1.12, 60.0].max, 1].min
        used.each { |name, value| totals[:phases][g][name] += name.is_a?(Symbol) ? value*spare : value }
      end
      totals[:queue] += queue[m]
      totals[:all] += all_full[m]
      totals[:refused] += refused[m]
      dropped += 1 if chance(0.1)
      now = busy.map { |b| [(b[m]/60).round, SLOTS].min }
      {t: (@from+60*(m+1)).round(3), type: 'snapshot', uptime_s: 60.0*(m+1), slots: 2*SLOTS, busy: now.sum, queued: (queue[m]/60).round,
       gpus: GPUS.each_with_index.map { |label, g| {gpu: g+1, label: label, state: 'ready', slots: SLOTS, busy: now[g], n_ctx: CONTEXT} },
       slot_seconds: [SLOTS*60.0*(m+1)]*2, busy_slot_seconds: totals[:busy].map { |s| s.round(3) }, full_seconds: totals[:full].dup, all_full_seconds: totals[:all],
       queue_seconds: totals[:queue].round(3), queue_peak: [(queue[m]/6).ceil, 8].min, refusals: {'queue_full' => totals[:refused]}.reject { |_, n| n.zero? },
       evictions: {'count' => dropped, 'bytes' => dropped/4, 'shadow' => dropped/9},
       gpu_phase_seconds: totals[:phases].map { |p| parts = p.slice(:prefill, :cache, :decode_batched).to_h { |k, s| [k, s.round(3)] }
                                                    {busy: (parts.values.sum*1.12).round(3), **parts, decode_alone: 0.0, other: (parts.values.sum*0.12).round(3)} },
       rows: totals[:phases].map { |p| p.select { |k, _| k.is_a?(Integer) }.to_h { |n, count| [n, count.round] } }}
    end
  end
end
