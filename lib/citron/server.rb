require 'io/wait'
require 'json'
require 'digest'
require 'securerandom'
require 'webrick'
require_relative '../citron'
require_relative 'errors'
require_relative 'chat'
require_relative 'prompt_cache'
require_relative 'replica'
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
      # steps shared with other requests (batched steps and batch
      # speculation rounds) count separately, as batched.
      def record_draft(rounds, proposed, accepted)
        @draft = (@draft || [0,0,0,0]).zip([rounds,proposed,accepted,0]).map(&:sum)
      end

      def record_batched(n = 1)
        @draft = (@draft || [0,0,0,0]).tap { |d| d[3] += n }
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
    # Largest request body read, images included.
    MAX_BODY = 64*1024**2
    class TooLarge < StandardError; end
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
    # Prompt cache budget in MiB: one GPU, and several (one store shared by
    # them, which may grow to the limit while the host has memory to spare).
    DEFAULT_CACHE_MIB = 8192
    DEFAULT_MULTI_GPU_CACHE_MIB = 10240
    DEFAULT_MULTI_GPU_CACHE_LIMIT_MIB = 20480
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

    # gpu_index: one Vulkan GPU index (or nil for the default GPU), or an
    # array of them. With several, each GPU holds its own replica of the
    # model with --parallel slots, all parking conversations in one shared
    # store, and the Router picks the replica for each request. Every
    # replica loads at startup, one after another; the endpoint serves as
    # soon as the first is ready.
    # loop_context: with looped, the adapter runs only for requests that ask
    # for it (loop_passes: 3), up to this many tokens each; without it, for all.
    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: nil,
                   cache_limit: nil,
                   cache_storage: :ram, mmproj: nil, model_id: nil, reasoning: Sampling::DEFAULT_EFFORT, seed: nil, max_output_tokens: nil,
                   queue_depth: DEFAULT_QUEUE_DEPTH, parallel: 1, quantum: 32, batch_decode: true, draft_batch_min: 2, draft_batch_adapt: false,
                   batch_speculate: false, cache_sync: nil, pin_prefixes: 0, cache_disk: nil, cache_disk_mib: DEFAULT_DISK_MIB, cache_disk_ttl: DEFAULT_DISK_TTL_HOURS,
                   cache_disk_save: DISK_SHUTDOWN_SECONDS, shutdown_grace: SHUTDOWN_GRACE_SECONDS, stable_header: true, cache_disk_overflow: 0,
                   share_prefixes: true, stable_prefill: false, stable_draft_window: false, request_log: nil, request_log_hours: RequestLog::DEFAULT_HOURS,
                   loop_context: nil, loop_draft: true, **sampling_options)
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
      @draft = draft
      raise ArgumentError, 'loop-on-request needs an adapter: add --looped FILE' if loop_context && !looped
      @looped = !!looped
      @loop_context = [loop_context, @capacity].min if loop_context
      gpus = gpu_index.is_a?(Array) ? gpu_index : [gpu_index]
      raise ArgumentError, 'expected distinct GPU indexes' if gpus.empty? || gpus.uniq.size != gpus.size
      raise ArgumentError, 'name each GPU by index' if gpus.size > 1 && !gpus.all?(Integer)
      @vocab = Vocab.open(path)
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
      multi = gpus.size > 1
      cache_ram ||= multi ? DEFAULT_MULTI_GPU_CACHE_MIB : DEFAULT_CACHE_MIB
      cache_limit ||= multi ? [DEFAULT_MULTI_GPU_CACHE_LIMIT_MIB, cache_ram].max : cache_ram
      raise ArgumentError, 'cache-size-max must be at least cache-size' if cache_limit < cache_ram
      # Background copies make moves cheap for the GPU a conversation leaves.
      cache_sync = multi if cache_sync.nil?
      @store = SessionStore.new(ram_mib: cache_ram, max_mib: cache_limit, storage: cache_storage)
      @store.watch
      if cache_disk
        raise ArgumentError, 'cache-disk needs --cache-storage ram' if cache_storage == :file
        @store.disk = DiskTier.new(cache_disk, max_mib: cache_disk_mib, ttl_hours: cache_disk_ttl,
                                   fingerprint: Server.disk_fingerprint(path, draft, looped, langfix))
        # GiB an hour of conversations evicted from RAM written to disk.
        @store.overflow = (cache_disk_overflow.to_f*1024**3).to_i
        warn format('citron: prompt cache disk tier at %s, %d entries from earlier runs', cache_disk, @store.disk.size)
      end
      @replicas = gpus.each_with_index.map do |gpu, i|
        # --cache-sessions counts per GPU: the store is shared.
        cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu,sessions:cache_sessions*gpus.size,
                                store:@store,images:@images,slots:parallel,batched:batch_decode,draft_batch_min:draft_batch_min,
                                draft_batch_adapt:draft_batch_adapt,batch_speculate:batch_speculate,sync:cache_sync,
                                pins:pin_prefixes,share:share_prefixes,draft_window:stable_draft_window,
                                stable:(stable_prefill.is_a?(Integer) ? stable_prefill : (PromptCache::FINE_SPACING if stable_prefill)),
                                loop_context:@loop_context,loop_draft:loop_draft)
        idle = -> { cache.sync_step } if cache_sync
        # One GPU loads lazily on its first request, as before.
        Replica.new(i, cache, SlotScheduler.new(parallel, quantum: quantum, name: multi ? "citron-gpu#{gpu}" : 'citron-gpu', idle: idle),
                    gpu_index: gpu, state: multi ? :loading : :ready)
      end
      @router = Router.new(@replicas)
      # The queue admits requests in order, one per slot, into the replica
      # the router picks; that replica's slot scheduler then gives the
      # admitted ones turns on its GPU.
      @scheduler = Scheduler.new(slots: Array.new(@replicas.size, parallel), depth: queue_depth)
      @created = Time.now.to_i
      @loader = Thread.new { load_replicas } if multi
    end

    # Older callers (and tests) set @cache and @slot_scheduler for one GPU.
    def replicas = @replicas ||= [Replica.new(0, @cache, @slot_scheduler)]
    def router = @router ||= Router.new(replicas)

    # Load one replica at a time, so that two model loads never compete for
    # host memory and disk; each serves requests as soon as it is ready.
    def load_replicas
      replicas.each do |replica|
        break if @closing
        @scheduler.disable(replica.index) unless replica.load || @closing
        @scheduler.changed
      end
    end

    def close
      @closing = true
      persist_cache
      replicas.each(&:close)
      @loader&.join
      @store&.close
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
      cancelled = replicas.sum(&:cancel_all)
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

    # Write the resident conversations, then the parked ones and pins, to
    # the disk tier before the replicas close (--cache-disk).
    def persist_cache
      disk = @store&.disk or return
      started = Profile.clock
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + (@cache_disk_save || DISK_SHUTDOWN_SECONDS)
      written = replicas.select(&:ready?).sum { |replica| replica.persist(disk, deadline) }
      written += @store.persist(deadline)
      warn format('citron: wrote %d prompt cache entries to %s in %.1f s', written, disk.dir, (Profile.clock-started)/1000)
    rescue StandardError => e
      warn "citron: could not write the prompt cache to disk: #{e.message}"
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
                 store = cache_store
                 res.body = (store ? store.stats.prometheus(store.occupancy) : +'') + slot_metrics + Profile.prometheus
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
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(request_body(req))
                 raise RequestError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(req, res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue TooLarge
      # A chunked body is cut off where it passed the limit.
      res.keep_alive = false if req['transfer-encoding'] && res.respond_to?(:keep_alive=)
      error(res, 413, 'Request body is too large')
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue LoopRefused => e
      res['Retry-After'] = '1' if e.status == 503
      error(res, e.status, e.message, e.code)
    rescue Scheduler::Closed
      error(res, 503, 'The server is shutting down', 'shutting_down')
    rescue Scheduler::Unavailable
      error(res, 503, 'No GPU could load the model', 'unavailable')
    rescue Scheduler::Full
      res['Retry-After'] = '1'
      error(res, 503, 'The server is busy; retry later', 'queue_full')
    rescue Scheduler::Cancelled, PromptCache::Cancelled
      # Cancelled by a shutdown, or the client is gone and reads nothing.
      return error(res, 503, 'The server is shutting down', 'shutting_down') if @closing
      error(res, 499, 'Client closed the request')
    rescue RequestError => e
      error(res, e.status, e.message, e.code, param: e.param, **e.details)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    # The request body as UTF-8, invalid bytes replaced.
    def request_body(req)
      length = req['content-length'].to_i
      if length > MAX_BODY
        # Read and dropped first: a client still sending gets the reply, not
        # a reset. One far over the limit is not worth the wait.
        req.body { |_| } if length <= 4*MAX_BODY
        raise TooLarge
      end
      read = +''.b
      # WEBrick passes the body to the block; a whole body is also accepted.
      whole = req.body do |chunk|
        read << chunk
        raise TooLarge if read.bytesize > MAX_BODY
      end
      text = read.empty? ? whole.to_s.dup : read
      raise TooLarge if text.bytesize > MAX_BODY
      text.force_encoding(Encoding::UTF_8).scrub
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
      if @loop_context
        looping = router.looping
        out << "# HELP citron_loop_slots Requests that may run three passes at once, by state.\n# TYPE citron_loop_slots gauge\n"
        out << %(citron_loop_slots{state="busy"} #{looping}\ncitron_loop_slots{state="idle"} #{[router.loop_slots - looping, 0].max}\n)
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
      passes = data.fetch('loop_passes', loop_passes.first)
      raise RequestError, 'loop_passes must be an integer' unless passes.is_a?(Integer)
      return passes if loop_passes.include?(passes)
      hint = passes == Qwen4Verifier::LOOPS && !@looped ? ' (start it with --looped FILE --loop-on-request)' : ''
      raise LoopRefused.new("this server runs loop_passes #{loop_passes.join(' or ')}, not #{passes}#{hint}", 'loop_unsupported')
    end

    def loop_properties
      return {passes: loop_passes} unless @looped
      return {passes: loop_passes, slots: @scheduler.slots, n_ctx: @capacity} unless @loop_context
      {passes: loop_passes, slots: router.loop_slots, busy: router.looping, n_ctx: @loop_context,
       prefill_batch: Qwen4PromptGraph::LOOP_BATCH}
    end

    def properties
      store = cache_store
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: @scheduler.slots,
       queue: {depth: @scheduler.depth, queued: @scheduler.queued},
       loop: loop_properties,
       replicas: replicas.map { |r| r.to_h.merge(processing: @scheduler.active(r.index)) },
       modalities: {vision: false, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}},
       **(store ? {prompt_cache: store.stats.to_h(store.occupancy)} : {})}
    end

    def slots
      queued = @scheduler.queued
      id = -1
      replicas.flat_map do |replica|
        busy = @scheduler.active(replica.index)
        Array.new(replica.slots) do |slot|
          {id: id += 1, is_processing: slot < busy, n_ctx: @capacity, n_queued: queued, gpu: replica.gpu_index}
        end
      end
    end

    # details: more fields for the error object, left out when nil.
    def error(res, status, message, code = nil, **details)
      res.status = status
      type = status >= 500 ? 'server_error' : 'invalid_request_error'
      res.body = JSON.generate(error: {message: message, type: type, code: code, **details.compact})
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
      # Many clients send null for a field they leave unset.
      data = data.compact
      refuse_unsupported(data)
      stream = data.fetch('stream',false)
      raise RequestError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise RequestError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise RequestError, 'return_progress must be boolean' unless [true,false].include?(progress)
      passes = requested_passes(data)
      # Several passes for this request alone, in one of the looped places.
      looping = !!@loop_context && passes > 1
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise RequestError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise RequestError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      # As llama.cpp reads it, 0 or less means no limit; the most candidates
      # the graphs return is the nearest to that.
      options[:top_k] = Sampling::MAX_TOP_K if options.key?(:top_k) && !options[:top_k].between?(1, Sampling::MAX_TOP_K)
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise RequestError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      # A key's looped conversation is another one, with a first line of its own.
      loops = looping ? passes : 1
      header_key = PromptCache.loop_key(cache_key, loops)
      effort, header_effort = efforts(data, header_key) if chat
      sampling = Sampling.new(reasoning: effort, header_effort: header_effort, draft: @draft, **@sampling_options.merge(options))
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), keep_tools: stable_header?) if chat
      sampling = steer(sampling, data, conversation)
      budget = reasoning_budget(data)
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise RequestError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
      ids = with_images(ids, conversation.images) if chat
      if looping && ids.length >= @loop_context
        raise LoopRefused.new("prompt has #{ids.length} tokens; with loop_passes #{passes} a request may hold #{@loop_context}", 'loop_context_exceeded')
      end
      room = (looping ? @loop_context : @capacity) - ids.length
      unless room.positive?
        # Clients that shorten the conversation and retry look for the code,
        # or for the words at the end.
        raise RequestError.new("prompt has #{ids.length} tokens with a context size of #{@capacity} (Prompt is too long)",
                               code: 'context_length_exceeded', prompt_tokens: ids.length, context_size: @capacity)
      end
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise RequestError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise RequestError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise RequestError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise RequestError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      reuse = data.fetch('cache_prompt',true)
      raise RequestError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      # What leads a chat prompt: a request that changes it shares no prefix
      # with the previous one. Only used to explain cache misses.
      header = [sampling.header_effort, conversation.tools].hash if chat
      remember_header(header_key, sampling.header_effort) if chat && reuse
      timings = Timings.new
      # Take a place in line before any response starts, so a full queue is a 503.
      if looping
        place = router.admit_loop or raise LoopRefused.new('every GPU already has a request with several passes; retry later', 'loop_busy', 503)
      end
      begin
        ticket = looping ? @scheduler.enqueue(passable: true) : @scheduler.enqueue
      rescue StandardError
        router.end_loop(place) if place
        raise
      end
      entry = {id: base[:id], started: Time.now.to_f, key: cache_key && Digest::SHA256.hexdigest(cache_key)[0, 8],
                    effort: effort, stream: stream, prompt_tokens: ids.size, limit: limit, timings: timings,
                    loop_passes: passes}
      socket = req.instance_variable_get(:@socket) if req.instance_variable_defined?(:@socket)
      routing = Router::Request.new(PromptCache.loop_key(cache_key, loops), replicas.size > 1 && reuse ? PromptCache.chain(ids) : nil, reuse, loops)
      plan = nil
      generate = proc do |on_position = nil, &emit|
        # Shown on the dashboard while it runs; logged when it ends.
        track(entry)
        router.start_loop(place) if place
        failure = nil
        ticket.run(cancelled: -> { Server.disconnected?(socket) }, on_position: on_position,
                   choose: lambda { |free|
                     plan = router.plan(free, routing)
                     router.begin_loop(place, plan.replica) if place && plan
                     plan&.replica
                   }) do |group|
          replica = replicas.fetch(group)
          entry[:gpu] = replica.label if replicas.size > 1
          # The conversation sits idle on a busier GPU: park it in the shared
          # store there, so that this one resumes it instead of prefilling.
          replicas.fetch(plan.move_from).release(plan.slot, plan.key, plan.size) if plan&.move_from
          # Prefill progress is written by the requesting thread, like tokens.
          report = timings.on_progress
          # Timings are read where they change, on the GPU thread. Progress
          # events carry no timings, so now is optional.
          deliver = ->(field, value, now = nil) { field.equal?(PROGRESS) ? report.call(value) : emit.call(field, value, now) }
          work = lambda do |pause, out|
            timings.on_progress = report && ->(fields) { out.call(PROGRESS, fields) }
            reason, usage = run_completion(timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key,
                                           pause, cache: replica.cache, header: header, loops: loops) { |field,value| out.call(field,value,timings.to_h) }
            stats = timings.to_h.merge(queue_ms: ticket.wait_ms)
            stats[:gpu] = replica.gpu_index if replicas.size > 1
            stats[:loop_passes] = passes
            ended = Server.budget_ended?(budget, usage)
            record_generation(stats, usage, ended)
            entry[:logged] = log_request(entry, reason, usage, stats, ended)
            warn request_line(base[:id], replicas.size > 1 ? replica.label : nil, ticket.wait_ms, stats, timings, cache_key, effort,
                              usage, ids, ended)
            [reason, usage, stats]
          end
          replica.run(sampling, ids, work, cancelled: -> { Server.disconnected?(socket) }, &deliver)
        end
      rescue Exception => e
        failure = e
        raise
      ensure
        router.end_loop(place) if place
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
        router.end_loop(place) if place
        raise
      end
    end

    # Fields that ask for something this server cannot do. Each error names
    # its field, for clients that retry without the one refused.
    def refuse_unsupported(data)
      refuse = ->(param, message) { raise RequestError.new(message, code: 'unsupported_parameter', param: param) }
      refuse.('n', 'only one choice is supported') unless data.fetch('n',1) == 1
      field = %w[logprobs logit_bias echo suffix].find { |name| data[name] && data[name] != {} }
      refuse.(field, 'log probabilities, logit bias, echo and suffix are unsupported') if field
      field = 'continue_final_message' if data['continue_final_message']
      field ||= 'add_generation_prompt' if data['add_generation_prompt'] == false
      refuse.(field, 'continuing a partial assistant message is unsupported') if field
      refuse.('response_format', 'only text output is supported') if data['response_format'] && data['response_format'] != {'type'=>'text'}
      refuse.('frequency_penalty', 'frequency_penalty is unsupported') unless data.fetch('frequency_penalty',0) == 0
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
    #
    # A key's later requests keep the effort its last prompt's first line
    # named (#remember_header) when that is safe: thinking off keeps it
    # whatever it was, and a lower thinking effort (low after high) keeps it
    # when the request sets a reasoning budget, which then bounds the
    # reasoning that the higher effort's line invites. A higher effort, or
    # a lower one without a budget, writes its own line.
    def efforts(data, key = nil)
      kwargs = data.fetch('chat_template_kwargs', {})
      raise RequestError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      named = data['reasoning_effort'] || kwargs['reasoning_effort']
      raise RequestError, 'reasoning_effort must be a string' unless named.nil? || named.is_a?(String)
      thinking = kwargs['enable_thinking'] if kwargs.key?('enable_thinking')
      raise RequestError, 'enable_thinking must be boolean' unless thinking.nil? || [true, false].include?(thinking)
      off = named == 'none' || (named.nil? && thinking == false)
      effort = off ? 'off' : Sampling::EFFORT_ALIASES.fetch(named, named)
      effort ||= thinking ? (@reasoning == 'off' ? 'high' : @reasoning) : @reasoning
      kept = @reasoning if off && stable_header? && @reasoning && @reasoning != 'off'
      prior = key && stable_header? && header_effort_of(key)
      if prior && prior != 'off' && effort
        if off
          kept = prior
        elsif effort != prior && Sampling::EFFORTS.index(prior) > Sampling::EFFORTS.index(effort) && reasoning_budget(data)
          kept = prior
        end
      end
      [effort, kept == effort ? nil : kept]
    end

    # Keys whose last prompt's first-line effort is remembered.
    HEADER_KEYS = 4096

    def header_effort_of(key)
      (@header_lock ||= Mutex.new).synchronize { (@header_efforts ||= {})[key] }
    end

    def remember_header(key, effort)
      return unless key && effort
      (@header_lock ||= Mutex.new).synchronize do
        efforts = (@header_efforts ||= {})
        efforts.delete(key)
        efforts[key] = effort
        efforts.delete(efforts.first[0]) while efforts.size > HEADER_KEYS
      end
    end

    # The request's reasoning budget and forced or refused tool calls, as
    # Sampling#steer takes them. reasoning_budget_tokens (or
    # thinking_budget_tokens), as llama.cpp reads it: -1 for no limit, or
    # the tokens of reasoning after which reasoning_budget_message and
    # </think> are forced, so that the reply still answers.
    def steer(sampling, data, conversation)
      budget = reasoning_budget(data)
      message = data.fetch('reasoning_budget_message', nil) || ''
      raise RequestError, 'reasoning_budget_message must be a string' unless message.is_a?(String)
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
        raise RequestError, 'reasoning_budget_tokens must be -1 or a nonnegative integer'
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
                cache_restored_at: stats[:cache_restored_at], draft_n: stats[:draft_n], draft_accepted: stats[:draft_n_accepted],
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
      store = cache_store or return
      store.stats.generation(prefill_ms: stats[:prompt_ms], decode_ms: stats[:predicted_ms], tokens: usage[:completion_tokens],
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
      raise RequestError, 'images need a server started with --mmproj' unless @images
      raise RequestError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map do |bytes|
        @images.ids(bytes)
      rescue ArgumentError => e
        # The bytes are not an image the encoder reads.
        raise RequestError, e.message
      end
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, pause = nil, cache: @cache, header: nil, loops: 1)
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      # Stop strings end the answer, not the reasoning before it.
      output = Output.new(thinking ? [] : stops, &emit)
      call_bytes = nil
      # Calls made inside the reasoning, with their text (no call: a broken
      # one after them). They count if the reply ends on them, </think> or
      # not; anything else after one makes it a draft.
      held = []
      # The whitespace after a </think> that left calls held.
      closed = nil
      release = lambda do |rest = ''.b|
        text = held.map(&:last).join.b + rest
        held.clear
        throw :stop, 'stop' unless text.empty? || output.write(text)
      end
      calls = 0
      reasoning_tokens = 0
      reason = catch(:stop) do
        answer = lambda do
          release.call
          output.finish
          field = :content
          thinking = false
          output = Output.new(stops, &emit)
        end
        cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings,
                        pause: pause, quantum: @quantum, header: header, **(loops > 1 ? {loops: loops} : {})) do |id|
          timings.record_token
          reasoning_tokens += 1 if thinking && !closed
          if closed
            piece = Vocab.piece(@vocab,id).b
            if id != @tool_start && piece.strip.empty?
              closed << piece
              next
            end
            # The reply goes on: the held calls were drafts.
            answer.call
            throw :stop, 'stop' unless closed.empty? || output.write(closed)
            closed = nil
          end
          if thinking
            if call_bytes && id == @tool_end
              body = call_bytes.force_encoding('UTF-8').scrub
              call_bytes = nil
              if (call = conversation.parse_call(body))
                held << [call, "<tool_call>#{body}</tool_call>".b]
              elsif held.empty?
                release.call("<tool_call>#{body}</tool_call>".b)
              else
                held << [nil, "<tool_call>#{body}</tool_call>".b]
              end
              next
            elsif call_bytes && id != @end_thinking
              call_bytes << Vocab.piece(@vocab,id)
              # A mention of the tag, not a call: back into the reasoning.
              start = call_bytes.lstrip
              if start.bytesize >= 10 && !start.start_with?('<function=')
                release.call('<tool_call>'.b + call_bytes)
                call_bytes = nil
              end
              next
            elsif id == @tool_start && conversation&.callable?
              call_bytes = +''.b
              next
            elsif !held.empty? && id != @end_thinking && (piece = Vocab.piece(@vocab,id)).b.strip.empty?
              held.last[1] << piece.b
              next
            end
            if id == @end_thinking && !call_bytes && !held.empty?
              closed = ''.b
              next
            end
            release.call(call_bytes ? '<tool_call>'.b + call_bytes : ''.b)
            call_bytes = nil
            if id == @end_thinking
              answer.call
            else
              throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
            end
          elsif call_bytes && id == @tool_end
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
          elsif id == @tool_start && conversation&.callable?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        # The reply ended on the calls its reasoning made.
        if thinking && !held.empty? && timings.predicted_n < limit
          held.each do |call,text|
            next output.write(text) unless call
            yield :tool_calls, [call.merge(index: calls)]
            calls += 1
          end
          held.clear
          output.write('<tool_call>'.b + call_bytes) if call_bytes
          call_bytes = nil
        end
        release.call unless held.empty?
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
