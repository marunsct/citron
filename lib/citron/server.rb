require 'io/wait'
require 'json'
require 'digest'
require 'securerandom'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'
require_relative 'request_log'
require_relative 'dashboard'
require_relative 'scheduler'
require_relative 'slot_scheduler'

module Citron
  class Server
    class Timings
      attr_reader :predicted_n, :cache_n
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress
      # How the prompt cache served this request (CacheStats::Outcome).
      attr_accessor :cache_outcome

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
      end

      # DFlash2 rounds: proposals drafted and accepted. Tokens decoded in
      # batched steps (no drafting) count separately.
      def record_draft(rounds, proposed, accepted)
        @draft = (@draft || [0,0,0,0]).zip([rounds,proposed,accepted,0]).map(&:sum)
      end

      def record_batched
        @draft = (@draft || [0,0,0,0]).tap { |d| d[3] += 1 }
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0,
         **draft_fields, **(@cache_outcome&.to_h || {})}
      end

      private def draft_fields
        return {} unless @draft
        rounds, proposed, accepted, batched = @draft
        {draft_rounds: rounds, draft_n: proposed, draft_n_accepted: accepted, draft_batched_n: batched}
      end

      # Where a running request is now, for the dashboard: queued (nil
      # until its prefill starts), prefilling, or decoding, with its rates
      # so far. Read from another thread; each field is written whole.
      def live
        return {phase: 'queued'} unless @start
        now = clock
        total = @cache_n + @prompt_n
        unless @decode_start
          done = @processed - @cache_n
          ms = now - @start
          return {phase: 'prefill', prompt_tokens: total, cached_tokens: @cache_n, processed: @processed,
                  prefill_ms: ms.round, prefill_per_second: ms.positive? ? (1000.0 * done / ms).round(1) : 0.0}
        end
        prompt_ms = @decode_start - @start
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {phase: 'decode', prompt_tokens: total, cached_tokens: @cache_n, processed: total, prefill_ms: prompt_ms.round,
         prefill_per_second: prompt_ms.positive? && @prompt_n.positive? ? (1000.0 * @prompt_n / prompt_ms).round(1) : 0.0,
         generated: @predicted_n, decode_ms: (now - @decode_start).round,
         decode_per_second: decode_ms.positive? ? (1000.0 * steps / decode_ms).round(1) : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze
    DEFAULT_QUEUE_DEPTH = 8
    # What this server can do beyond llama-server's API, for clients to look
    # up in /props under citron.features.
    FEATURES = %w[cache_release cache_pin cache_pin_tokens].freeze
    # A loop_passes that this server cannot serve, or not now. Never answered
    # with another number of passes: the caller chose, and compares.
    class LoopRefused < StandardError
      attr_reader :status, :code
      def initialize(message, code, status = 400)
        super(message)
        @status, @code = status, code
      end
    end
    # Tokens a looped request may hold with --loop-on-request.
    DEFAULT_LOOP_CONTEXT = 65_536
    # The one place for a request with several passes. A request takes it
    # before it queues (nil when it is taken, so that the caller can refuse at
    # once), says when it starts to wait, and gives it back. One that never
    # starts, because its response was dropped, loses it after CLAIM_TIMEOUT
    # seconds, somewhat later than its place in line (Scheduler's
    # claim_timeout).
    class LoopPlace
      Claim = Struct.new(:at, :started)
      CLAIM_TIMEOUT = 15

      def initialize
        @lock = Mutex.new
      end

      def take
        @lock.synchronize do
          now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          @claim = nil if @claim && !@claim.started && now - @claim.at > CLAIM_TIMEOUT
          @claim = Claim.new(now, false) unless @claim
        end
      end

      def start(claim) = @lock.synchronize { claim.started = true }
      def release(claim) = @lock.synchronize { @claim = nil if claim.equal?(@claim) }
      # Looped requests that wait or run.
      def busy = @claim ? 1 : 0
    end
    PROGRESS = Object.new.freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      raise ArgumentError, 'Build the llama.cpp chat UI with rake chat_ui' unless ui
      log = RequestLog.new(options.delete(:request_log), hours: options.delete(:request_log_hours) || RequestLog::DEFAULT_HOURS)
      # The server's own log goes to hourly files beside the request log too.
      $stderr = log.tee($stderr)
      app = new(path, request_log: log, **options)
      server = app.http(host, port, ui)
      yield server, app if block_given?
      url_host = host.include?(':') ? "[#{host}]" : host
      app.start_snapshots
      warn "Citron chat UI at http://#{url_host}:#{port}/, dashboard at http://#{url_host}:#{port}/dashboard"
      warn format('citron: request log in %s, kept %g hours (%d records loaded)', log.dir, log.hours, log.size) if log.dir
      server.start
    ensure
      app&.close
      log&.close
      $stderr = $stderr.instance_variable_get(:@io) if $stderr.is_a?(RequestLog::Tee)
    end

    # loop_context: with looped, the adapter runs only for requests that ask
    # for it (loop_passes: 3), up to this many tokens each; without it, for all.
    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192,
                   cache_storage: :ram, mmproj: nil, model_id: nil, reasoning: Sampling::DEFAULT_EFFORT, seed: nil, max_output_tokens: nil,
                   queue_depth: DEFAULT_QUEUE_DEPTH, parallel: 1, quantum: 32, batch_decode: true, draft_batch_min: 2, draft_batch_adapt: false,
                   cache_disk: nil, cache_disk_mib: DEFAULT_DISK_MIB, cache_disk_ttl: DEFAULT_DISK_TTL_HOURS,
                   cache_disk_save: DISK_SHUTDOWN_SECONDS, shutdown_grace: SHUTDOWN_GRACE_SECONDS, stable_header: true,
                   share_prefixes: true, stable_prefill: false, request_log: nil, request_log_hours: RequestLog::DEFAULT_HOURS,
                   loop_context: nil, loop_draft: true, pin_prefixes: 0, cache_park_thin: false,
                   hold_openings: 0, **sampling_options)
      # A directory, or a RequestLog that Server.listen made.
      @request_log = request_log.is_a?(RequestLog) ? request_log : RequestLog.new(request_log, hours: request_log_hours)
      @started_at = Time.now
      @cache_disk_save, @shutdown_grace = cache_disk_save, shutdown_grace
      @stable_header = stable_header
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      raise ArgumentError, 'parallel must be a positive integer' unless parallel.is_a?(Integer) && parallel.positive?
      raise ArgumentError, 'quantum must be a positive integer' unless quantum.is_a?(Integer) && quantum.positive?
      # Like llama-server, the slots split the context between them.
      @capacity = context_size / parallel
      @quantum = quantum
      Generation.validate_model(@model, @capacity)
      @name = model_id || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      @draft, @gpu_index = draft, gpu_index
      raise ArgumentError, 'loop-on-request needs an adapter: add --looped FILE' if loop_context && !looped
      @looped = !!looped
      @loop_context = [loop_context, @capacity].min if loop_context
      @loop_place = LoopPlace.new
      @vocab = Vocab.open(path)
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
      @cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,
                               storage:cache_storage,images:@images,slots:parallel,batched:batch_decode,
                               draft_batch_min:draft_batch_min,draft_batch_adapt:draft_batch_adapt,share:share_prefixes,
                               stable:(PromptCache::FINE_SPACING if stable_prefill),loop_context:@loop_context,loop_draft:loop_draft,
                               pins:pin_prefixes,park_thin:cache_park_thin,hold:hold_openings)
      if cache_disk
        raise ArgumentError, 'cache-disk needs --cache-storage ram' if cache_storage == :file
        @cache.disk = DiskTier.new(cache_disk, max_mib: cache_disk_mib, ttl_hours: cache_disk_ttl,
                                   fingerprint: Server.disk_fingerprint(path, draft, looped, langfix))
        warn format('citron: prompt cache disk tier at %s, %d entries from earlier runs', cache_disk, @cache.disk.size)
      end
      # The queue admits requests in order, one per slot; the slot scheduler
      # then gives the admitted ones turns on the GPU.
      @scheduler = Scheduler.new(slots: parallel, depth: queue_depth)
      @slot_scheduler = SlotScheduler.new(parallel, quantum: quantum)
      @created = Time.now.to_i
      @watch = Queue.new
      @watcher = Thread.new { watch_memory }
    end

    def close
      @closing = true
      @watch&.push(:close)
      @watcher&.join
      persist_cache
      @slot_scheduler&.close
      @cache.close
      @images&.close
      @request_log&.close
      Vocab.close(@vocab)
      warn format('citron: stopped in %.1f s', Profile.clock/1000 - @stop_started) if @stop_started
    end

    # Seconds a shutdown may spend writing the prompt cache to disk. A
    # process manager must wait longer than SHUTDOWN_GRACE_SECONDS, about as
    # long again for the cancelled requests to stop, and this, before it
    # kills the server.
    DISK_SHUTDOWN_SECONDS = 30
    # Seconds running requests may take to finish once the server is asked
    # to stop; then they are cancelled.
    SHUTDOWN_GRACE_SECONDS = 5
    # Seconds to wait for cancelled requests to stop (each stops at its next
    # pause point: after a prefill chunk or a few tokens).
    CANCEL_WAIT_SECONDS = 15

    # From a signal handler, where nothing may take a lock: the first call
    # drains the server on a thread of its own and then stops http (whose
    # #start returns, and Server.listen closes the server, writing the
    # prompt cache to disk); a later call exits at once.
    def stop(http)
      if @stop_requested
        warn 'citron: second stop signal; exiting without saving the prompt cache'
        exit!(1)
      end
      @stop_requested = true
      Thread.new do
        begin
          drain
        rescue Exception => e
          warn "citron: draining failed: #{e.message}"
        ensure
          http.shutdown
        end
      end
    end

    # Refuse new requests, send queued ones away (503), give running ones
    # shutdown_grace seconds to finish, then cancel them, so that the
    # server stops in seconds instead of after its longest generation.
    def drain
      @stop_started = Profile.clock/1000
      @closing = true
      queued = @scheduler.queued
      @scheduler.close
      running = @scheduler.active
      warn format('citron: stopping: %d running and %d queued requests; running ones get %.0f s to finish', running, queued, @shutdown_grace)
      return if wait_idle(@shutdown_grace)
      cancelled = @slot_scheduler.cancel_all
      warn "citron: cancelled #{cancelled} requests"
      warn 'citron: requests are still running; stopping anyway' unless wait_idle(CANCEL_WAIT_SECONDS)
    end

    def wait_idle(seconds)
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + seconds
      until @scheduler.active.zero?
        return false if Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline
        sleep 0.05
      end
      true
    end

    def closing? = !!@closing

    # Every second, on a thread of its own: when the host runs short of
    # memory, trim the prompt cache on the GPU thread between requests
    # (PromptCache#relieve), and return memory that evictions freed.
    def watch_memory(interval = 1.0)
      until @watch.pop(timeout: interval)
        begin
          @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { @cache.relieve }) if !@closing && @cache.pressure?
          @cache.memory.release
        rescue StandardError => e
          warn "citron: prompt cache memory check failed: #{e.message}" unless @closing
        end
      end
    end

    # Finished requests and minute snapshots of the last 24 hours (see
    # RequestLog), and the requests running now.
    def request_log = @request_log ||= RequestLog.new
    def started_at = @started_at ||= Time.now
    def model_name = @name

    def live_requests
      list = (@live_lock ||= Mutex.new).synchronize { (@live ||= {}).values.map(&:dup) }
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
      occupancy = @cache.respond_to?(:occupancy) ? @cache.occupancy : {}
      totals = @cache.respond_to?(:stats) ? @cache.stats.to_h : {}
      {slots: @scheduler.slots, busy: busy, queued: @scheduler.queued,
       gpus: [{gpu: @gpu_index, label: 'GPU', state: 'ready', slots: @scheduler.slots, busy: busy}],
       store_bytes: %i[parked_bytes shadow_bytes pin_bytes checkpoint_bytes].sum { |k| occupancy[k].to_i },
       store_budget_bytes: occupancy[:budget_bytes], store_limit_bytes: occupancy[:limit_bytes],
       store_entries: occupancy[:parked_entries], host_available_bytes: occupancy[:host_available_bytes],
       process_anon_bytes: occupancy[:process_anon_bytes],
       cache_requests: totals[:requests], cached_tokens: totals.dig(:prompt_tokens, :cached),
       computed_tokens: totals.dig(:prompt_tokens, :computed)}
    end

    def start_snapshots = request_log.snapshots { snapshot }
    DEFAULT_DISK_MIB = 65_536
    DEFAULT_DISK_TTL_HOURS = 24

    # What a disk entry is only valid for: the model and drafter files and
    # the options that change the cached states.
    def self.disk_fingerprint(path, draft, looped, langfix)
      files = [path, draft, looped].compact.map { |f| [File.expand_path(f), File.size(f), File.mtime(f).to_i] }
      # Not Array#hash: it is seeded per process.
      Digest::SHA256.hexdigest(Marshal.dump([DiskTier::FORMAT, files, !!langfix]))
    end

    # Write the resident and parked conversations to the disk tier before
    # the GPU thread stops (--cache-disk).
    def persist_cache
      disk = @cache&.disk or return
      started = Profile.clock
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + (@cache_disk_save || DISK_SHUTDOWN_SECONDS)
      written = @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { @cache.persist(disk, deadline) }).to_i
      warn format('citron: wrote %d prompt cache entries to %s in %.1f s', written, disk.dir, (Profile.clock-started)/1000)
    rescue StandardError => e
      warn "citron: could not write the prompt cache to disk: #{e.message}"
    end

    def close
      persist_cache
      @slot_scheduler&.close
      @cache.close
      @images&.close
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      %w[/v1 /props /slots /health /tools /metrics /stats /dashboard].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron', loop_passes: loop_passes}
      result = case route
               when '/health' then {status: 'ok'}
               when '/props' then properties
               when '/metrics'
                 return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                 res['Content-Type'] = 'text/plain; version=0.0.4; charset=utf-8'
                 res.body = (@cache.respond_to?(:stats) ? @cache.stats.prometheus(@cache.occupancy) : +'') + slot_metrics
                 return
               when '/tools' then []
               when '/dashboard', '/dashboard/'
                 return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                 res['Content-Type'] = 'text/html; charset=utf-8'
                 res['Cache-Control'] = 'no-cache'
                 res.body = Dashboard.html
                 return
               when '/stats' then Dashboard.stats(self, req.query)
               when '/stats/requests'
                 return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
                 return export_requests(req, res)
               when '/slots' then slots
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{@name}" then model
               when '/v1/chat/completions', '/v1/completions', '/v1/cache/release'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return res.body = JSON.generate(release_cache(data, req['x-conversation-id'])) if route == '/v1/cache/release'
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(req, res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue LoopRefused => e
      res['Retry-After'] = '1' if e.status == 503
      error(res, e.status, e.message, e.code)
    rescue Scheduler::Closed
      error(res, 503, 'The server is shutting down', 'shutting_down')
    rescue Scheduler::Full
      res['Retry-After'] = '1'
      error(res, 503, 'The server is busy; retry later', 'queue_full')
    rescue Scheduler::Cancelled, PromptCache::Cancelled
      # Cancelled by a shutdown, or the client is gone and reads nothing.
      return error(res, 503, 'The server is shutting down', 'shutting_down') if @closing
      error(res, 499, 'Client closed the request')
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    # Busy and total slots now, and requests waiting for one.
    def slot_metrics
      out = +"# HELP citron_slots Request slots, by state.\n# TYPE citron_slots gauge\n"
      busy = @scheduler.active
      out << %(citron_slots{state="busy"} #{busy}\ncitron_slots{state="idle"} #{[@scheduler.slots - busy, 0].max}\n)
      out << "# HELP citron_queued_requests Requests waiting for a slot.\n# TYPE citron_queued_requests gauge\n"
      out << "citron_queued_requests #{@scheduler.queued}\n"
      if @loop_context
        looping = loop_place.busy
        out << "# HELP citron_loop_slots The place for a request with three passes, by state.\n# TYPE citron_loop_slots gauge\n"
        out << %(citron_loop_slots{state="busy"} #{looping}\ncitron_loop_slots{state="idle"} #{1 - looping}\n)
      end
      out
    rescue StandardError
      ''
    end

    # The loop_passes that requests may name. A server without
    # --loop-on-request runs every request the same way.
    def loop_passes
      return [1] unless @looped
      @loop_context ? [1, Qwen4Verifier::LOOPS] : [Qwen4Verifier::LOOPS]
    end

    # How many passes a request asks for, by default one where it may choose.
    def requested_passes(data)
      passes = data['loop_passes']
      passes = loop_passes.first if passes.nil?
      raise ArgumentError, 'loop_passes must be an integer' unless passes.is_a?(Integer)
      return passes if loop_passes.include?(passes)
      hint = passes == Qwen4Verifier::LOOPS && !@looped ? ' (start it with --looped FILE --loop-on-request)' : ''
      raise LoopRefused.new("this server runs loop_passes #{loop_passes.join(' or ')}, not #{passes}#{hint}", 'loop_unsupported')
    end

    # Tests build a server without #initialize.
    def loop_place = @loop_place ||= LoopPlace.new

    def loop_properties
      return {passes: loop_passes} unless @looped
      return {passes: loop_passes, slots: @scheduler.slots, n_ctx: @capacity} unless @loop_context
      {passes: loop_passes, slots: 1, busy: loop_place.busy, n_ctx: @loop_context,
       prefill_batch: Qwen4PromptGraph::LOOP_BATCH}
    end

    def properties
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: @scheduler.slots,
       queue: {depth: @scheduler.depth, queued: @scheduler.queued},
       loop: loop_properties,
       modalities: {vision: false, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}},
       citron: {features: FEATURES},
       **(@cache.respond_to?(:stats) ? {prompt_cache: @cache.stats.to_h(@cache.occupancy)} : {})}
    end

    # POST /v1/cache/release {"prompt_cache_key": KEY}: the conversations of
    # KEY are finished. Their parked histories go, and those still in a GPU
    # slot are the first to make way.
    def release_cache(data, conversation_id)
      key = data.fetch('prompt_cache_key', conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a nonempty string' unless key.is_a?(String) && !key.empty?
      keys = [key, PromptCache.loop_key(key, Qwen4Verifier::LOOPS)]
      @slot_scheduler.run(@cache.configuration(nil, nil), ->(_pause, _out) { @cache.release(keys) }, slotless: true)
    end

    # The tokens of a prompt that citron.cache_pin keeps for every conversation
    # that opens the same way, nil if it does not ask for that: at most the
    # number it gives, or with true all but the turn that the model is to
    # write, which other conversations do not share.
    def pin_position(data, ids, chat)
      fields = data.fetch('citron', {})
      raise ArgumentError, 'citron must be an object' unless fields.is_a?(Hash)
      pin = fields.fetch('cache_pin', false)
      return if pin == false
      unless pin == true || (pin.is_a?(Integer) && pin.positive?)
        raise ArgumentError, 'citron.cache_pin must be boolean or a positive number of tokens'
      end
      turn, = @specials.find { |_, text, _| text == '<|im_start|>' } if chat
      whole = (ids.rindex(turn) if turn) || ids.size-1
      pin == true ? whole : [pin, whole].min
    end

    def slots
      busy = @scheduler.active
      Array.new(@scheduler.slots) { |id| {id: id, is_processing: id < busy, n_ctx: @capacity, n_queued: @scheduler.queued} }
    end

    def error(res, status, message, code = nil)
      res.status = status
      type = status >= 500 ? 'server_error' : 'invalid_request_error'
      res.body = JSON.generate(error: {message: message, type: type, code: code})
    end

    # A queued client that closed its connection makes the socket readable at
    # EOF. Peeking leaves any pipelined request bytes for WEBrick.
    def self.disconnected?(socket)
      return false unless socket && !socket.closed?
      return false unless socket.wait_readable(0)
      socket.recv_nonblock(1, Socket::MSG_PEEK, exception: false).then { |data| data == '' || data.nil? }
    rescue IOError, SystemCallError
      true
    end

    def completion(req, res, data, chat, conversation_id)
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || (data['logit_bias'] && data['logit_bias'] != {}) || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, logit bias, echo and suffix are unsupported'
      end
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      passes = requested_passes(data)
      # Several passes for this request alone, in the looped place.
      looping = !!@loop_context && passes > 1
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      effort, header_effort = efforts(data) if chat
      sampling = Sampling.new(reasoning: effort, header_effort: header_effort, draft: @draft, **@sampling_options.merge(options))
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), keep_tools: stable_header?) if chat
      sampling = steer(sampling, data, conversation)
      budget = reasoning_budget(data)
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
      ids = with_images(ids, conversation.images) if chat
      pin = pin_position(data, ids, chat)
      # Nothing after a number of tokens is read, pinned or not.
      ids = ids.first(pin+1) if pin && data['citron']['cache_pin'] != true
      if looping && ids.length >= @loop_context
        raise LoopRefused.new("prompt has #{ids.length} tokens; with loop_passes #{passes} a request may hold #{@loop_context}", 'loop_context_exceeded')
      end
      room = (looping ? @loop_context : @capacity) - ids.length
      raise ArgumentError, "prompt has #{ids.length} tokens with a context size of #{@capacity}" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'citron.cache_pin needs n_predict or max_tokens 0' if pin && limit != 0
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || pin || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      # What leads a chat prompt: a request that changes it shares no prefix
      # with the previous one. Only used to explain cache misses.
      header = [sampling.header_effort, conversation.tools].hash if chat
      timings = Timings.new
      # Take a place in line before any response starts, so a full queue is a 503.
      if looping
        place = loop_place.take or raise LoopRefused.new('another request with several passes is running; retry later', 'loop_busy', 503)
      end
      begin
        ticket = @scheduler.enqueue
      rescue StandardError
        loop_place.release(place) if place
        raise
      end
      entry = {id: base[:id], started: Time.now.to_f, key: cache_key && Digest::SHA256.hexdigest(cache_key)[0, 8],
                    effort: effort, stream: stream, prompt_tokens: ids.size, limit: limit, timings: timings,
                    loop_passes: passes}
      socket = req.instance_variable_get(:@socket) if req.instance_variable_defined?(:@socket)
      loops = looping ? passes : 1
      generate = proc do |on_position = nil, &emit|
        # Shown on the dashboard while it runs; logged when it ends.
        track(entry)
        loop_place.start(place) if place
        failure = nil
        ticket.run(cancelled: -> { Server.disconnected?(socket) }, on_position: on_position) do
          # Prefill progress is written by the requesting thread, like tokens.
          report = timings.on_progress
          # Timings are read where they change, on the GPU thread. Progress
          # events carry no timings, so now is optional.
          deliver = ->(field, value, now = nil) { field.equal?(PROGRESS) ? report.call(value) : emit.call(field, value, now) }
          work = lambda do |pause, out|
            timings.on_progress = report && ->(fields) { out.call(PROGRESS, fields) }
            reason, usage = run_completion(timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key,
                                           pause, header: header, loops: loops, pin: pin) { |field,value| out.call(field,value,timings.to_h) }
            stats = timings.to_h.merge(queue_ms: ticket.wait_ms)
            stats[:loop_passes] = passes
            ended = Server.budget_ended?(budget, usage)
            record_generation(stats, usage, ended)
            entry[:logged] = log_request(entry, reason, usage, stats, ended)
            warn request_line(base[:id], nil, ticket.wait_ms, stats, timings, cache_key, effort, usage, ids, ended)
            [reason, usage, stats]
          end
          @slot_scheduler.run(@cache.configuration(sampling, ids), work, prepare: -> { @cache.prepare(sampling, ids) }, &deliver)
        end
      rescue Exception => e
        failure = e
        raise
      ensure
        loop_place.release(place) if place
        untrack(entry, failure)
      end
      begin
        if stream
          stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                          progress && timings, ticket)
        else
          complete_response(res, base, chat, generate)
        end
      rescue Exception
        ticket.cancel
        loop_place.release(place) if place
        raise
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil, ticket = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        send_event = ->(obj) { socket.write("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        # Report the place in line while queued. With return_progress this is an
        # event that clients can show; otherwise an SSE comment, which clients
        # ignore and which also detects a closed connection early.
        on_position = lambda do |ahead|
          if progress
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], queue_position: ahead))
          else
            socket.write(": queued #{ahead}\n\n")
          end
        end
        reason, usage, stats = generate.call(on_position) { |field,value,now| chunk.call(field, value, nil, live_timings && now) }
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        socket.write("data: [DONE]\n\n")
      rescue Errno::EPIPE, Errno::ECONNRESET, IOError, Scheduler::Cancelled, PromptCache::Cancelled
        # Closing the browser stream unwinds the active GPU request or leaves the queue.
        shutting_down(send_event, socket) if @closing
      rescue Scheduler::Closed
        shutting_down(send_event, socket)
      rescue StandardError => e
        warn "citron: #{e.full_message}"
        send_event.call(error: {type: 'server_error', message: 'Inference failed'})
        socket.write("data: [DONE]\n\n")
      ensure
        # WEBrick may never call the body when the client is already gone.
        ticket&.cancel
      end
    end

    # Tell a streaming client that the server stopped its request.
    def shutting_down(send_event, socket)
      send_event.call(error: {type: 'server_error', code: 'shutting_down', message: 'The server is shutting down'})
      socket.write("data: [DONE]\n\n")
    rescue StandardError
      nil
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    # Thinking off or tool_choice none keep the prompt's first line (default).
    def stable_header? = @stable_header != false

    # The reasoning effort of a chat request, and the effort its prompt's
    # first line names when they differ (nil when they do not). Turning
    # thinking off with enable_thinking=false (or reasoning_effort none)
    # keeps the first line of the conversation's other requests, so that
    # its cached prefix still holds: only the generation prompt closes the
    # thinking block, and off's sampling defaults apply. reasoning_effort
    # off (or --no-stable-header) writes off into the first line instead.
    def efforts(data)
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      named = data['reasoning_effort'] || kwargs['reasoning_effort']
      raise ArgumentError, 'reasoning_effort must be a string' unless named.nil? || named.is_a?(String)
      thinking = kwargs['enable_thinking'] if kwargs.key?('enable_thinking')
      raise ArgumentError, 'enable_thinking must be boolean' unless thinking.nil? || [true, false].include?(thinking)
      off = named == 'none' || (named.nil? && thinking == false)
      effort = off ? 'off' : Sampling::EFFORT_ALIASES.fetch(named, named)
      effort ||= thinking ? (@reasoning == 'off' ? 'high' : @reasoning) : @reasoning
      kept = @reasoning if off && stable_header? && @reasoning && @reasoning != 'off'
      [effort, kept]
    end

    # The request's reasoning budget and forced or refused tool calls, as
    # Sampling#steer takes them. reasoning_budget_tokens (or
    # thinking_budget_tokens), as llama.cpp reads it: -1 for no limit, or
    # the tokens of reasoning after which reasoning_budget_message and
    # </think> are forced, so that the reply still answers.
    def steer(sampling, data, conversation)
      budget = reasoning_budget(data)
      message = data.fetch('reasoning_budget_message', nil) || ''
      raise ArgumentError, 'reasoning_budget_message must be a string' unless message.is_a?(String)
      budget_ids = (message.empty? ? [] : Vocab.tokens(@vocab, message, false, false)) + [@end_thinking] if budget
      answer_ids = banned = nil
      if conversation&.call_required? && @tool_start
        name = conversation.forced_function
        answer_ids = [@tool_start] + (name ? Vocab.tokens(@vocab, "\n<function=#{name}>\n", false, false) : [])
      elsif conversation && !conversation.callable? && !conversation.tools.empty? && @tool_start
        banned = [@tool_start]
      end
      sampling.steer(budget: budget, budget_ids: budget_ids, answer_ids: answer_ids, banned: banned)
    end

    def reasoning_budget(data)
      budget = data.fetch('reasoning_budget_tokens') { data.fetch('thinking_budget_tokens', nil) }
      budget = nil if budget == -1
      unless budget.nil? || (budget.is_a?(Integer) && budget >= 0)
        raise ArgumentError, 'reasoning_budget_tokens must be -1 or a nonnegative integer'
      end
      budget
    end

    # Whether the budget ended the reasoning: past the budget, every token
    # of the thinking block (its </think> counted) was forced.
    def self.budget_ended?(budget, usage)
      reasoning = usage.dig(:completion_tokens_details, :reasoning_tokens) || 0
      !!budget && reasoning > budget
    end

    def track(entry)
      entry[:started] = Time.now.to_f
      (@live_lock ||= Mutex.new).synchronize { (@live ||= {})[entry[:id]] = entry }
    end

    # A request that ended without a reply is logged too, with its status.
    def untrack(entry, error)
      @live_lock.synchronize { @live.delete(entry[:id]) }
      return if entry[:logged]
      status = case error
               when nil then 'ok'
               when Scheduler::Full then 'rejected'
               when Scheduler::Cancelled, PromptCache::Cancelled, Errno::EPIPE, Errno::ECONNRESET, IOError
                 @closing ? 'shutdown' : 'cancelled'
               when Scheduler::Closed then 'shutdown'
               else 'error'
               end
      stats = entry[:timings].to_h rescue {}
      log_request(entry, nil, nil, stats, false, status: status)
    rescue StandardError
      nil
    end

    # One record per request for the dashboard and the 24 h log.
    def log_request(entry, reason, usage, stats, ended, status: 'ok')
      reasoning = usage&.dig(:completion_tokens_details, :reasoning_tokens)
      prompt = stats[:cache_n].to_i + stats[:prompt_n].to_i
      record = {id: entry[:id], status: status, finish_reason: reason, gpu: entry[:gpu], key: entry[:key], effort: entry[:effort],
                stream: entry[:stream], duration_ms: ((Time.now.to_f - entry[:started]) * 1000).round,
                queue_ms: stats[:queue_ms]&.round, prompt_tokens: prompt.positive? ? prompt : entry[:prompt_tokens],
                cached_tokens: stats[:cache_n].to_i, prefill_tokens: stats[:prompt_n].to_i,
                prefill_ms: stats[:prompt_ms].to_f.round, prefill_per_second: stats[:prompt_per_second].to_f.round(1),
                generated_tokens: stats[:predicted_n].to_i, reasoning_tokens: reasoning, budget_ended: ended || nil,
                decode_ms: stats[:predicted_ms].to_f.round, decode_per_second: stats[:predicted_per_second].to_f.round(1),
                cache_path: stats[:cache_path], cache_reason: stats[:cache_reason], cache_diverged_at: stats[:cache_diverged_at],
                cache_restored_at: stats[:cache_restored_at], cache_held_ms: stats[:cache_held_ms]&.round, draft_n: stats[:draft_n], draft_accepted: stats[:draft_n_accepted],
                draft_batched_n: stats[:draft_batched_n], loop_passes: (entry[:loop_passes] if entry[:loop_passes].to_i > 1)}
      request_log.add(record.compact)
      true
    rescue StandardError
      false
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

    def record_generation(stats, usage, ended)
      return unless @cache.respond_to?(:stats)
      @cache.stats.generation(prefill_ms: stats[:prompt_ms], decode_ms: stats[:predicted_ms], tokens: usage[:completion_tokens],
                             reasoning: usage.dig(:completion_tokens_details, :reasoning_tokens) || 0,
                             budget_ended: ended)
    rescue StandardError
      nil
    end

    # Openings fingerprinted in the request log: equal hashes in different
    # conversations show how much prompt they could share.
    OPENINGS = [2048, 4096, 8192, 16_384].freeze

    # One line per request: when it ended, how it waited, prefilled and
    # decoded, how the cache served it, and what drives its cost.
    def request_line(id, gpu, wait_ms, stats, timings, key, effort, usage, ids, ended = false)
      line = format("%s citron %s%s: queued %.0f ms; prefill %d tokens (%.2f tok/s), %d cached%s; decode %d tokens (%.2f tok/s)",
                    Time.now.strftime('%Y-%m-%dT%H:%M:%S.%L%z'), id, gpu ? " on #{gpu}" : '', wait_ms, stats[:prompt_n],
                    stats[:prompt_per_second], stats[:cache_n], timings.cache_outcome ? " (#{timings.cache_outcome.describe})" : '',
                    stats[:predicted_n], stats[:predicted_per_second])
      notes = []
      notes << "key #{Digest::SHA256.hexdigest(key)[0, 8]}" if key
      notes << "effort #{effort}" if effort
      notes << "#{stats[:loop_passes]} passes" if stats[:loop_passes].to_i > 1
      reasoning = usage.dig(:completion_tokens_details, :reasoning_tokens)
      notes << "reasoning #{reasoning}#{ended ? ' (budget ended it)' : ''}" if reasoning&.positive?
      if stats[:draft_n]
        notes << format('draft %d/%d accepted in %d rounds, %d batched', stats[:draft_n_accepted], stats[:draft_n],
                        stats[:draft_rounds], stats[:draft_batched_n])
      end
      openings = OPENINGS.select { |n| ids.size > n }.map { |n| "#{n / 1024}k #{Digest::SHA256.hexdigest(ids[0, n].pack('l<*'))[0, 8]}" }
      notes << "opening #{openings.join(' ')}" unless openings.empty?
      notes.empty? ? line : "#{line}; #{notes.join(', ')}"
    end

    # Each <|image_pad|> of an image part becomes that image's tokens.
    def with_images(ids, images)
      return ids if images.empty?
      raise ArgumentError, 'images need a server started with --mmproj' unless @images
      raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map { |bytes| @images.ids(bytes) }
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, pause = nil, header: nil, loops: 1, pin: nil)
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      reasoning_tokens = 0
      reason = catch(:stop) do
        @cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings,
                        pause: pause, quantum: @quantum, header: header, **(loops > 1 ? {loops: loops} : {}), **{pin: pin}.compact) do |id|
          timings.record_token
          reasoning_tokens += 1 if thinking
          if call_bytes && id == @tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(@vocab,id)
          elsif id == @tool_start && !thinking && conversation&.callable?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          elsif thinking && id == @end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
        output.finish
        if timings.predicted_n == limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      usage = {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: timings.cache_n},
               completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}
      usage[:completion_tokens_details] = {reasoning_tokens: reasoning_tokens} if reasoning_tokens.positive?
      [reason, usage]
    end
  end
end
