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
          {**entry, age_ms: ((now - entry[:started]) * 1000).round, **timings.live}
        end.sort_by { |e| e[:started] }
      end

      # What GET /stats reports about the server now, also each minute's
      # snapshot in the request log.
      def snapshot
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
         computed_tokens: totals.dig(:prompt_tokens, :computed), evictions: totals[:evictions]}
      end

      # Counters over the replies' content (Reply).
      def reply_stats = @reply_stats ||= ReplyStats.new

      def start_snapshots = request_log.snapshots { snapshot }

      private

      # Guards @live. Made when the server is: two first requests that each
      # made their own would lose one of the entries.
      def live_lock = @live_lock ||= Mutex.new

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
        out << service_metrics << refusal_metrics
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
