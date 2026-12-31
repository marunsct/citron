module Citron
  module Dashboard
    # How full the slots were and what the GPUs did over a window, from the
    # counters in the minute snapshots of the request log. They grow until the
    # server stops, so the difference of two readings is exact. A run is the
    # snapshots of one server process; the counters of each start at 0.
    module Usage
      extend self

      # Snapshots hold the counters since they hold uptime_s. A server that
      # logged without them only has samples (#levels).
      def runs(snapshots)
        list = snapshots.select { |s| s['uptime_s'] && s['slot_seconds'] }
        list.slice_when { |a, b| began(b)-began(a) > 2 || b['uptime_s'] < a['uptime_s'] }.to_a
      end

      # What the counters grew by since from. Keys as in the snapshot, with
      # the lists as hashes by GPU label, and :seconds that they cover.
      def totals(snapshots, from)
        sum = {seconds: 0.0, gpus: {}, all_full_seconds: 0.0, queue_seconds: 0.0, refusals: Hash.new(0), evictions: Hash.new(0)}
        runs(snapshots).each do |run|
          last = run.last
          # A process that started inside the window counted from 0 in it. Of
          # another one, the first reading is only something to compare with.
          base = began(last) >= from ? {} : run.first
          next if base.equal?(last)
          sum[:seconds] += last['uptime_s'] - base['uptime_s'].to_f
          %i[all_full_seconds queue_seconds].each { |name| sum[name] += last[name.to_s].to_f - base[name.to_s].to_f }
          %i[refusals evictions].each { |name| grown(last[name.to_s], base[name.to_s]) { |k, n| sum[name][k] += n } }
          add_gpus(sum[:gpus], last, base)
        end
        sum
      end

      # The mean slots in use and requests waiting between one snapshot and the
      # next: [[from, to, busy, waiting], ...].
      def levels(snapshots)
        before = nil
        snapshots.map do |s|
          t, up = s['t'].to_f, s['uptime_s']
          same = before && up && before['uptime_s'] && (began(s)-began(before)).abs <= 2
          start = same ? before['t'].to_f : [t - [up || 60, 60].min, before && before['t'].to_f].compact.max
          counted = up && s['busy_slot_seconds'] && (same || up <= 90)
          base = same ? before : {}
          before = s
          seconds = same ? t-start : up.to_f
          next [start, t, s['busy'].to_f, s['queued'].to_f] unless counted && seconds.positive?
          [start, t, (s['busy_slot_seconds'].sum - base['busy_slot_seconds'].to_a.sum)/seconds, (s['queue_seconds'].to_f - base['queue_seconds'].to_f)/seconds]
        end
      end

      private

      def began(snapshot) = snapshot['t'] - snapshot['uptime_s']

      def add_gpus(sum, last, base)
        last['gpus'].each_with_index do |gpu, i|
          into = sum[gpu['label']] ||= {slot_seconds: 0.0, busy_slot_seconds: 0.0, full_seconds: 0.0, phases: Hash.new(0.0), rows: Hash.new(0)}
          %i[slot_seconds busy_slot_seconds full_seconds].each { |name| into[name] += last[name.to_s][i].to_f - base[name.to_s].to_a[i].to_f }
          grown(last['gpu_phase_seconds'].to_a[i], base['gpu_phase_seconds'].to_a[i]) { |phase, seconds| into[:phases][phase] += seconds }
          grown(last['rows'].to_a[i], base['rows'].to_a[i]) { |rows, n| into[:rows][rows.to_i] += n }
        end
      end

      def grown(now, before)
        now.to_h.each { |name, value| (more = value - before.to_h.fetch(name, 0)).positive? && yield(name, more) }
      end
    end
  end
end
