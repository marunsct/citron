require_relative '../build'
require_relative '../metrics'
require_relative '../profile'

module Citron
  class Server
    # What the server does now and did: /stats, /metrics, the request log.
    module Stats
      # Finished requests and minute snapshots of the last 24 hours (see
      # RequestLog), and the requests running now.
      def request_log = @request_log ||= RequestLog.new
      def started_at = @started_at ||= Time.now
      def model_name = @name

      def live_requests
        list = live_lock.synchronize { (@live ||= {}).values.map(&:dup) }
        now = Time.now.to_f
        list.map do |entry|
          timings = entry.delete(:timings)
          {**entry, age_ms: ((now - entry[:arrived]) * 1000).round, **timings.live}
        end.sort_by { |e| e[:started] }
      end

      # What GET /stats reports about the server now, also each minute's
      # snapshot in the request log. The counters only grow: two snapshots
      # tell what happened between them. Lists hold one value for each of gpus.
      # minute: this one starts a new minute for queue_peak.
      def snapshot(minute: false)
        busy = @scheduler.active
        store = cache_store
        occupancy = store&.occupancy || {}
        totals = store&.stats&.to_h || {}
        {slots: @scheduler.slots, busy: busy, queued: @scheduler.queued,
         gpus: replicas.map { |r| {gpu: r.gpu_index, label: r.label, state: r.state, slots: r.slots, busy: @scheduler.active(r.index)} },
         store_bytes: %i[parked_bytes shadow_bytes pin_bytes checkpoint_bytes].sum { |k| occupancy[k].to_i },
         store_budget_bytes: occupancy[:budget_bytes], store_limit_bytes: occupancy[:limit_bytes],
         store_entries: occupancy[:parked_entries], host_available_bytes: occupancy[:host_available_bytes],
         process_anon_bytes: occupancy[:process_anon_bytes],
         cache_requests: totals[:requests], cached_tokens: totals.dig(:prompt_tokens, :cached),
         computed_tokens: totals.dig(:prompt_tokens, :computed), evictions: totals[:evictions],
         **@scheduler.usage(reset: minute).transform_values { |v| v.is_a?(Array) ? v.map { |s| s.round(3) } : v.round(3) },
         refusals: tally_lock.synchronize { tallies[:refusals].select { |_, n| n.positive? } }, gpu_phase_seconds: gpu_phases, rows: step_rows}
      end

      # What each GPU's thread spent its time on (Profile), in seconds.
      def gpu_phases
        gpu_times.map do |busy, sections|
          {busy: busy, **Profile.phases(busy, sections)}.to_h { |phase, ms| [phase.to_sym, (ms/1000).round(3)] }
        end
      end

      # Each GPU's batched steps, by the requests that shared one.
      def step_rows = gpu_times.map { |_, sections| Profile.rows(sections) }

      # Histograms over the finished requests.
      def metrics = @metrics || live_lock.synchronize { @metrics ||= Metrics.new }

      # Counters over the replies' content (Reply).
      def reply_stats = @reply_stats ||= ReplyStats.new

      def start_snapshots = request_log.snapshots { snapshot(minute: true) }

      private

      # Guards @live. Made when the server is: two first requests that each
      # made their own would lose one of the entries.
      def live_lock = @live_lock ||= Mutex.new

      # [busy ms, sections] of each replica's thread (Profile.lifetime), in
      # the order of the replicas; nothing for one that has not run yet.
      def gpu_times
        times = Profile.lifetime.to_h { |thread, *rest| [thread, rest] }
        replicas.map { |r| times.fetch(r.slot_scheduler.name, [0.0, {}]) }
      end

      # The store (and CacheStats) shared by every replica, if there is one.
      def cache_store
        return @store if @store
        cache = replicas.first&.cache
        cache.store if cache.respond_to?(:store)
      end

      # Busy and total slots now, and requests waiting for one.
      def slot_metrics
        out = +"# HELP citron_slots Request slots, by state.\n# TYPE citron_slots gauge\n"
        busy = @scheduler.active
        out << %(citron_slots{state="busy"} #{busy}\ncitron_slots{state="idle"} #{[@scheduler.slots - busy, 0].max}\n)
        out << "# HELP citron_queued_requests Requests waiting for a slot.\n# TYPE citron_queued_requests gauge\n"
        out << "citron_queued_requests #{@scheduler.queued}\n"
        out << usage_metrics << about_metrics
        out << service_metrics << refusal_metrics << auth_metrics
        if @loop_context
          queued = router.loops_queued
          looping = router.looping - queued
          out << "# HELP citron_loop_slots Requests that may run three passes at once, by state.\n# TYPE citron_loop_slots gauge\n"
          out << %(citron_loop_slots{state="busy"} #{looping}\ncitron_loop_slots{state="idle"} #{[router.loop_slots - looping, 0].max}\n)
          out << "# HELP citron_loop_queued_requests Looped requests that wait for another to end (--loop-queue).\n"
          out << "# TYPE citron_loop_queued_requests gauge\ncitron_loop_queued_requests #{queued}\n"
        end
        out
      rescue StandardError
        ''
      end

      def usage_metrics
        usage = @scheduler.usage
        by_gpu = ->(values) { replicas.map { |r| [nil, {gpu: gpu_name(r)}, values[r.index].round(3)] } }
        rows = replicas.zip(step_rows).flat_map { |r, steps| steps.map { |n, count| [nil, {gpu: gpu_name(r), rows: n}, count] } }
        [[:slot_seconds_total, 'counter', 'Slots in service or still in use, summed over time.', by_gpu.(usage[:slot_seconds])],
         [:slot_busy_seconds_total, 'counter', 'Slots in use, summed over time.', by_gpu.(usage[:busy_slot_seconds])],
         [:slots_full_seconds_total, 'counter', 'Time with every slot of the GPU in use.', by_gpu.(usage[:full_seconds])],
         [:all_slots_full_seconds_total, 'counter', 'Time with no free slot on any GPU in service.', [[nil, {}, usage[:all_full_seconds].round(3)]]],
         [:queue_wait_seconds_total, 'counter', 'Requests waiting for a slot, summed over time.', [[nil, {}, usage[:queue_seconds].round(3)]]],
         [:queue_peak, 'gauge', 'Most requests that waited at once since the last minute snapshot.', [[nil, {}, usage[:queue_peak]]]],
         [:decode_step_rows_total, 'counter', 'Batched decode steps, by the requests that shared one.', rows]].map { |metric| Metrics.text(*metric) }.join
      end

      # Facts as the labels of a constant 1. context: of the largest slot.
      # shapes: the slots and context of each of gpus, as --slots takes them.
      def about_metrics
        gpus = replicas.map { |r| gpu_name(r) }.join(',')
        shapes = replicas.map { |r| "#{r.slots}x#{r.capacity || @capacity}" }.join(',')
        config = {slots: @scheduler.slots, context: @capacity, gpus: gpus, shapes: shapes, preset: @config&.dig(:values, 'preset')}
        Metrics.text(:build_info, 'gauge', 'The commit and the shader compiler that this server runs.', [[nil, BUILD.slice(:commit, :glslc), 1]]) <<
          Metrics.text(:config_info, 'gauge', 'Slots of all GPUs, tokens of the largest one, GPUs, slots and tokens of a slot on each, and preset.', [[nil, config, 1]])
      end

      # GET /stats/requests?hours=H or since=EPOCH, &format=jsonl: the logged
      # requests (type=snapshot for the snapshots).
      def export_requests(req, res)
        query = req.query
        since = Float(query['since']) if query['since']
        since ||= Time.now.to_f - Float(query['hours']) * 3600 if query['hours']
        type = query.fetch('type', 'request')
        type = nil if type == 'all'
        list = request_log.records(since: since, type: type, limit: query['limit']&.to_i)
        if query['format'] == 'jsonl'
          res['Content-Type'] = 'application/x-ndjson'
          res.body = list.map { |r| JSON.generate(r) << "\n" }.join
        else
          res.body = JSON.generate(list)
        end
      rescue ArgumentError, TypeError
        error(res, 400, 'since and hours must be numbers')
      end
    end
  end
end
