require_relative '../build'
require_relative '../dashboard'
require_relative '../gpu_sysfs'
require_relative '../metrics'
require_relative '../profile'

module Citron
  class Server
    # What the server does now and did: /stats, /metrics, the request log.
    module Stats
      # Seconds between two readings of the counters and the GPUs' sensors, and
      # how long readings are kept.
      READ_SECONDS = 5
      READINGS_SECONDS = 3600
      # Refusals that are no completion request turned away: anything without
      # the key or for another host name counts there.
      NOT_COMPLETIONS = %w[unauthorized host_not_allowed].freeze

      # Whether requests for a path end in #serve_stats.
      def self.path?(path) = path.start_with?('/stats/')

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
          where = timings.live
          # One that waits to run again has no GPU any more.
          entry.delete(:gpu) if where[:phase] == 'queued'
          {**entry, slot: timings.slot, age_ms: ((now - entry[:arrived]) * 1000).round, **where}.compact
        end.sort_by { |e| e[:started] }
      end

      # Kept answers of /stats and /stats/window. Those of /stats/timeline have
      # a place of their own: they do not wait until a day is added up.
      def stats_cache = @stats_cache || live_lock.synchronize { @stats_cache ||= Dashboard::Cache.new }
      def timeline_cache = @timeline_cache || live_lock.synchronize { @timeline_cache ||= Dashboard::Cache.new }
      # The options in force, by name.
      def settings = @config&.dig(:values) || {}
      # What the sensors of each GPU said last (GpuSysfs#read).
      def hardware = replicas.zip(@hardware || []).map { |r, values| {gpu: r.label, **(values || {})} }
      # How the GPUs were matched to the kernel's cards: 'pci' or 'order'.
      def hardware_by = @sysfs&.matched
      def uptime = Time.now - started_at

      # What GET /stats reports about the server now, also each minute's
      # snapshot in the request log. The counters only grow: two snapshots
      # tell what happened between them. Lists hold one value for each of gpus.
      # minute: this one starts a new minute for queue_peak.
      def snapshot(minute: false)
        busy = @scheduler.active
        store = cache_store
        occupancy = store&.occupancy || {}
        totals = store&.stats&.to_h || {}
        {uptime_s: uptime.round(1), slots: @scheduler.slots, reserved_slots: reserved_slots, busy: busy, queued: @scheduler.queued,
         gpus: replicas.map { |r| {gpu: r.gpu_index, label: r.label, state: r.state, slots: r.slots, busy: @scheduler.active(r.index), n_ctx: r.capacity || @capacity} },
         store_bytes: %i[parked_bytes shadow_bytes pin_bytes checkpoint_bytes].sum { |k| occupancy[k].to_i },
         store_kinds: %i[parked shadow pin checkpoint].to_h { |kind| [kind, occupancy[:"#{kind}_bytes"].to_i] },
         store_budget_bytes: occupancy[:budget_bytes], store_limit_bytes: occupancy[:limit_bytes],
         store_entries: occupancy[:parked_entries], host_available_bytes: occupancy[:host_available_bytes],
         host_floor_bytes: occupancy[:host_floor_bytes], process_anon_bytes: occupancy[:process_anon_bytes],
         disk_bytes: occupancy[:disk_bytes], disk_entries: occupancy[:disk_entries],
         cache_requests: totals[:requests], cached_tokens: totals.dig(:prompt_tokens, :cached),
         computed_tokens: totals.dig(:prompt_tokens, :computed), evictions: totals[:evictions],
         **@scheduler.usage(reset: minute).transform_values { |v| v.is_a?(Array) ? v.map { |s| s.round(3) } : v.round(3) },
         refusals: tally_lock.synchronize { tallies[:refusals].select { |_, n| n.positive? } }, gpu_phase_seconds: gpu_phases, rows: step_rows,
         hw: @hardware}.compact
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

      def start_snapshots
        read_usage
        request_log.snapshots(every: READ_SECONDS, sample: method(:take_readings)) { snapshot(minute: true) }
      end

      # GET /stats/now: health, slots and running requests, for a page that
      # asks every second. It looks at each slot and request once, and at
      # nothing that grows. admin: whether whoever asks may use /admin ('open',
      # or 'token' if they need one).
      def stats_now(admin: nil)
        live = live_requests
        waiting = live.select { |r| r[:phase] == 'queued' }
        lists = slot_lists(live)
        {now: Time.now.to_f.round(3), health: health.last[:status], uptime_s: uptime.round, model: model_name, logged: request_log.added, admin: admin,
         queue: {waiting: @scheduler.queued, oldest_ms: waiting.map { |r| r[:phase_ms] }.max, depth: @scheduler.depth, reserved: reserved_slots}.compact,
         loops: (loop_properties.slice(:slots, :busy, :queued) if @loop_context),
         gpus: replicas.map do |r|
           {gpu: gpu_name(r), label: r.label, state: r.state, error: (r.error&.message if r.failed?), slots: r.slots, busy: @scheduler.active(r.index), n_ctx: r.capacity || @capacity,
            hw: @hardware&.at(r.index), slot_list: lists[r.index].map { |slot| slot.except(:assigned) }}.compact
         end,
         live: live.map { |r| r.slice(*LIVE, *(:loop_passes if r[:loop_passes].to_i > 1)).compact }, **recent_usage(live)}.compact
      end

      # The slots that only requests of high priority may take, nil without any.
      def reserved_slots = (@scheduler.reserve if @scheduler.reserve.positive?)

      # Of a running request, what /stats/now shows (/stats has the rest).
      LIVE = %i[id gpu slot key label priority requeued phase phase_ms age_ms prompt_tokens cached_tokens processed generated decode_per_second blocked_ms].freeze

      private

      def serve_stats(req, res)
        return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(req.request_method)
        res['Cache-Control'] = 'no-store'
        case req.path
        when '/stats/now' then res.body = JSON.generate(stats_now(admin: @admin_token ? 'token' : ('open' if local?(req))))
        when '/stats/window' then res.body = JSON.generate(Dashboard.report(self, req.query))
        when '/stats/timeline' then res.body = JSON.generate(timeline(req.query))
        when '/stats/requests' then export_requests(req, res)
        when '/stats/misses/text' then miss_texts(req, res)
        when %r{\A/stats/requests/([^/]+)\z}
          record = request_log.find($1)
          return error(res, 404, 'The request log has no such request (it lists them when they end)', 'not_found') unless record
          res.body = JSON.generate(record)
        else error(res, 404, 'Unknown endpoint')
        end
      end

      # GET /stats/timeline?seconds=N (600 by default).
      def timeline(query)
        seconds = Float(query.fetch('seconds', 600), exception: false)
        raise RequestError.new('seconds must be a positive number', param: 'seconds') unless seconds&.finite? && seconds.positive?
        seconds = [seconds, Dashboard::Timeline::MOST_SECONDS].min
        timeline_cache.fetch(:timeline, seconds/60, points: Dashboard::Timeline::POINTS) do
          now = Time.now.to_f
          ran = request_log.records(since: now-seconds, type: 'request')
          [Dashboard::Timeline.build(now, seconds, ran + running_records, replicas.map { |r| [r.label, r.slots] }), ran.size]
        end
      end

      # The requests that run now, as their records would be if they ended now.
      def running_records
        list = live_lock.synchronize { (@live ||= {}).values.map(&:dup) }
        list.map do |entry|
          account = entry[:timings].account.transform_values { |v| tenths(v) }
          JSON.parse(JSON.generate({v: RequestLog::VERSION, status: 'running', running: true, **entry.slice(:id, :arrived, :key, :label, :gpu), **account}.compact))
        end
      end

      # For each replica, its slots: who holds each, and for whom an idle one
      # keeps its conversation. busy counts as many as hold a slot: a request
      # that got one but has not started has not said which (assigned).
      def slot_lists(live = live_requests)
        started = live.reject { |r| r[:phase] == 'queued' }.group_by { |r| r[:gpu] }
        replicas.map do |replica|
          mine = started[replica.label] || (replicas.one? ? started[nil] : nil) || []
          by_slot = mine.select { |r| r[:slot] }.to_h { |r| [r[:slot], r] }
          held = replica.residents.to_h { |resident| [resident.slot, resident] }
          list = Array.new(replica.slots) do |slot|
            request, resident = by_slot[slot], held[slot]
            if request
              tokens = request[:processed] ? request[:processed]+request[:generated].to_i : nil
              {slot: slot, busy: true, key: request[:key], tokens: tokens, request: request[:id]}
            else
              tokens = resident&.size.to_i
              {slot: slot, busy: !!resident&.busy, key: (resident_key(resident) if tokens.positive?), tokens: (tokens if tokens.positive?),
               passes: (resident.loops if resident&.loops.to_i > 1)}
            end.compact
          end
          missing = @scheduler.active(replica.index) - list.count { |slot| slot[:busy] }
          list.reject { |slot| slot[:busy] }.first([missing, 0].max).each { |slot| slot[:assigned] = true }
          list
        end
      end

      # As the logs name it: without the mark that keeps looped histories apart.
      def resident_key(resident) = key_name(resident.key&.delete_suffix("\0loop#{Qwen4Verifier::LOOPS}"))

      # On the statistics thread, every READ_SECONDS.
      def take_readings
        read_usage
        read_hardware
      end

      def read_hardware
        @sysfs ||= GpuSysfs.new
        # Once: listing the devices opens Vulkan.
        @hardware_dirs ||= @sysfs.locate(replicas.map { |r| r.gpu_index || @plan&.at(r.index)&.[](:gpu) })
        @hardware = replicas.map { |r| @sysfs.read(@hardware_dirs[r.gpu_index || @plan&.at(r.index)&.[](:gpu)]) }
      end

      # The counters now, for #recent_usage to compare with.
      Reading = Struct.new(:at, :busy, :slots, :full, :all_full, :queue, :refused, :tokens)

      # tokens: of finished replies, and what the running ones have so far.
      def reading(live)
        usage = @scheduler.usage
        Reading.new(monotonic, *usage.values_at(:busy_slot_seconds, :slot_seconds, :full_seconds, :all_full_seconds, :queue_seconds),
                    tally_lock.synchronize { tallies[:refusals].except(*NOT_COMPLETIONS).values.sum }, cache_store&.stats&.generated.to_i + live.sum { |r| r[:generated].to_i })
      end

      def read_usage
        at = reading(live_requests)
        # Replaced, never changed: #now reads it on other threads.
        @readings = (@readings || []).drop_while { |r| r.at < at.at-READINGS_SECONDS } << at
      end

      # How full the server was in the last minute, and what it refused in the
      # last hour, or since the start.
      def recent_usage(live)
        readings = @readings or return {}
        last = reading(live)
        minute = readings[(readings.bsearch_index { |r| r.at > last.at-60 } || readings.size)-1] || readings.first
        minute = readings.first if minute.at > last.at-60
        seconds = last.at-minute.at
        share = ->(part, whole) { whole.positive? ? part.fdiv(whole).round(3) : 0.0 }
        {last_minute: {seconds: seconds.round(1), busy_share: last.busy.zip(minute.busy, last.slots, minute.slots).map { |b, b0, s, s0| share.(b-b0, s-s0) },
                       full_share: last.full.zip(minute.full).map { |a, b| share.(a-b, seconds) }, all_full_share: share.(last.all_full-minute.all_full, seconds),
                       queue_seconds: (last.queue-minute.queue).round(1), refused: last.refused-minute.refused,
                       # A reply that was cancelled meanwhile does not count.
                       generated_per_second: seconds.positive? ? [(last.tokens-minute.tokens)/seconds, 0.0].max.round(1) : 0.0},
         last_hour: {seconds: (last.at-readings.first.at).round, refused: last.refused-readings.first.refused}}
      end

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
        out << hardware_metrics << service_metrics << refusal_metrics << auth_metrics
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

      # What the kernel tells of each GPU (GpuSysfs), as of the last reading.
      def hardware_metrics
        rows = replicas.zip(@hardware || []).map { |r, values| [{gpu: gpu_name(r)}, values || {}] }
        one = ->(field) { rows.filter_map { |gpu, values| [nil, gpu, values[field]] if values[field] } }
        [[:gpu_temperature_celsius, 'Temperature by sensor.', rows.flat_map { |gpu, values| values[:temp_c].to_h.map { |sensor, t| [nil, {**gpu, sensor: sensor}, t] } }],
         [:gpu_power_watts, 'Power that the card draws.', one.(:power_w)],
         [:gpu_vram_used_bytes, 'Memory in use on the card, whoever holds it.', one.(:vram_used)],
         [:gpu_link_width, 'Lanes of the narrowest PCIe link between the card and the processor.', one.(:link_width)]]
          .map { |name, help, samples| samples.empty? ? '' : Metrics.text(name, 'gauge', help, samples) }.join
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
      # requests (type=snapshot for the snapshots), oldest first, the newest
      # limit of them. after=ID: only those logged after that one. status, gpu,
      # key (a part of the key, label or id), cause and min_ms pick some.
      def export_requests(req, res)
        query = req.query
        since = Float(query['since']) if query['since']
        since ||= Time.now.to_f - Float(query['hours']) * 3600 if query['hours']
        type = query.fetch('type', 'request')
        type = nil if type == 'all'
        limit = query['limit'] ? query['limit'].to_i : (200 if query['after'])
        wanted = record_filter(query)
        list = request_log.records(since: since, type: type, after: query['after'], limit: (limit unless wanted))
        return error(res, 404, 'The request log no longer has the request that after names', 'not_found') unless list
        list = list.select(&wanted).then { |some| limit ? some.last(limit) : some } if wanted
        if query['format'] == 'jsonl'
          res['Content-Type'] = 'application/x-ndjson'
          res.body = list.map { |r| JSON.generate(r) << "\n" }.join
        else
          res.body = JSON.generate(list)
        end
      rescue ArgumentError, TypeError
        error(res, 400, 'since, hours and min_ms must be numbers')
      end

      # Whether a record is one that the query asks for, or nil for all.
      def record_filter(query)
        status, gpu, cause = query.values_at('status', 'gpu', 'cause')
        text = query['key']&.downcase
        least = Float(query['min_ms']) if query['min_ms']
        return unless status || gpu || cause || text || least
        lambda do |r|
          (status.nil? || r['status'] == status || r['finish_reason'] == status) && (gpu.nil? || r['gpu'] == gpu) &&
            (cause.nil? || r['cache_cause'] == cause) && (least.nil? || r['duration_ms'].to_f >= least) &&
            (text.nil? || r.values_at('key', 'label', 'id', 'client_id').any? { |name| name&.downcase&.include?(text) })
        end
      end
    end
  end
end
