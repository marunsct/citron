require 'digest'
require_relative '../build'
require_relative '../plan'
require_relative '../prompt_cache'
require_relative '../replica'
require_relative '../request_log'
require_relative '../router'
require_relative '../scheduler'
require_relative '../slot_scheduler'
require_relative 'service'

module Citron
  class Server
    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../../#{p}", __dir__) }.freeze
    DEFAULT_QUEUE_DEPTH = 8
    # Tokens a looped request may hold with --loop-on-request.
    DEFAULT_LOOP_CONTEXT = 65_536
    # Tokens of a reply's limit that --thinking-guard keeps for the answer.
    DEFAULT_ANSWER_RESERVE = 1024
    # Prompt cache budget in MiB: one GPU, and several (one store shared by
    # them, which may grow to the limit while the host has memory to spare).
    DEFAULT_CACHE_MIB = 8192
    DEFAULT_MULTI_GPU_CACHE_MIB = 10240
    DEFAULT_MULTI_GPU_CACHE_LIMIT_MIB = 20480

    DEFAULT_DISK_MIB = 65_536
    DEFAULT_DISK_TTL_HOURS = 24
    # Host memory of a parked conversation, with its checkpoints.
    MIN_SESSION_MIB = 256
    TYPICAL_SESSION_MIB = 1024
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

    # banner: what to say of the settings first (Setup#report).
    def self.listen(path, host: '127.0.0.1', port: 8080, banner: nil, **options)
      ui = ui_dir
      log = RequestLog.new(options.delete(:request_log), hours: options.delete(:request_log_hours) || RequestLog::DEFAULT_HOURS)
      # The server's own log goes to hourly files beside the request log too.
      $stderr = log.tee($stderr)
      warn "citron: #{Build.describe}"
      warn banner if banner
      app = new(path, request_log: log, **options)
      warn "citron: anyone who can reach #{host} may use this server; --api-key-file FILE asks them for a key" unless Auth.loopback?(host) || app.key?
      server = app.http(host, port, ui)
      yield server, app if block_given?
      url = "http://#{host.include?(':') ? "[#{host}]" : host}:#{server.config[:Port]}"
      app.start_snapshots
      warn 'citron: the chat UI is not built (rake chat_ui); serving the API and the dashboard without it' unless ui
      warn "Citron #{ui ? "chat UI at #{url}/" : "API at #{url}/v1"}, dashboard at #{url}/dashboard"
      warn format('citron: request log in %s, kept %g hours (%d records loaded)', log.dir, log.hours, log.size) if log.dir
      server.start
    ensure
      app&.close
      log&.close
      $stderr = $stderr.instance_variable_get(:@io) if $stderr.is_a?(RequestLog::Tee)
    end

    # Where the bundled chat UI was built, or nil.
    def self.ui_dir = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }

    # What a disk entry is only valid for: the model and drafter files and
    # the options that change the cached states.
    def self.disk_fingerprint(path, draft, looped, langfix)
      files = [path, draft, looped].compact.map { |f| [File.expand_path(f), File.size(f), File.mtime(f).to_i] }
      # Not Array#hash: it is seeded per process.
      Digest::SHA256.hexdigest(Marshal.dump([DiskTier::FORMAT, files, !!langfix]))
    end

    # Starting and stopping: the options, the replicas and their loading, the
    # listener, and writing the prompt cache to disk on the way out.
    module Boot
      # gpu_index: one Vulkan GPU index (or nil for the default GPU), or an
      # array of them. With several, each GPU holds its own replica of the
      # model with --parallel slots, all parking conversations in one shared
      # store, and the Router picks the replica for each request. Every
      # replica loads at startup, one after another; the endpoint serves as
      # soon as the first is ready.
      # loop_context: with looped, the adapter runs only for requests that ask
      # for it (loop_passes: 3), up to this many tokens each; without it, for all.
      # config, plan: for /props to show, and to tell whether a GPU has room for
      # the model again. config: every setting's value, and where those that
      # somebody gave come from (Config#to_h and #sources). plan: Setup#to_a.
      # engine: makes the prompt cache of each replica from its index, its GPU
      # index, the tokens a slot holds and the slots; by default a PromptCache
      # with the options here. With another engine (test/support/fake_engine.rb)
      # the file at path need only hold a vocabulary.
      # gpu_fail_after, gpu_retry: failures in a row that take a GPU out of
      # service, and seconds between attempts to load it again (0: never, for
      # either). retry_check: called with the replica before an attempt; false
      # skips it. By default: whether plan fits the GPU (Service#room?).
      # api_key, api_key_file, check_host, allow_host: see Auth. model_alias:
      # other names that requests may give the model. sse_keepalive: seconds a
      # stream may be silent (0: for ever), by default what each API needs.
      # retry_after: the Retry-After of a refused request, in seconds or :auto.
      # context_size, parallel: the tokens of a GPU and the slots that split
      # them, as one number each for every GPU, or an array with one for each.
      # loop_queue: looped requests that may wait for a GPU to loop on.
      # queue_age_limit, reserve_slots: as Scheduler has them. prefill_turn: as
      # PromptCache. max_request_seconds: how long a request may run, its wait
      # in line not counted. honor_parallel_tool_calls: whether a request's
      # parallel_tool_calls false counts. client_priority_hints: whether what
      # clients say to any server tells how urgent a request is (Priority).
      # loop_quantum: as quantum, for them. admin_token: opens /admin to other
      # machines (Admin). hold_openings: PromptCache's hold.
      def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: nil,
                     cache_limit: nil,
                     cache_storage: :ram, mmproj: nil, model_id: nil, reasoning: Sampling::DEFAULT_EFFORT, seed: nil, max_output_tokens: nil,
                     queue_depth: DEFAULT_QUEUE_DEPTH, parallel: 1, quantum: 32, batch_decode: true, draft_batch_min: 2, draft_batch_adapt: false,
                     batch_speculate: false, cache_sync: nil, pin_prefixes: 0, cache_disk: nil, cache_disk_mib: DEFAULT_DISK_MIB, cache_disk_ttl: DEFAULT_DISK_TTL_HOURS,
                     cache_disk_save: DISK_SHUTDOWN_SECONDS, shutdown_grace: SHUTDOWN_GRACE_SECONDS, stable_header: true, cache_disk_overflow: 0,
                     share_prefixes: true, stable_prefill: false, stable_draft_window: false, request_log: nil, request_log_hours: RequestLog::DEFAULT_HOURS,
                     loop_context: nil, loop_draft: true, protect_siblings: true, cache_explain_text: false, cache_park_thin: false,
                     draft_copy: false, thinking_guard: false, reasoning_budget: nil, answer_reserve: DEFAULT_ANSWER_RESERVE,
                     thinking_loop_detect: 'log', tool_call_recovery: 'safe', guided_output: false, guided_fallback: 'fail',
                     config: nil, plan: nil, engine: nil,
                     api_key: nil, api_key_file: nil, check_host: false, allow_host: nil, model_alias: nil, sse_keepalive: nil,
                     gpu_fail_after: Replica::FAIL_AFTER, gpu_retry: GPU_RETRY_SECONDS, retry_check: nil, retry_after: nil,
                     loop_queue: 0, loop_quantum: nil, admin_token: nil, queue_age_limit: 30, reserve_slots: 0, prefill_turn: nil, hold_openings: 0,
                     max_request_seconds: nil, honor_parallel_tool_calls: false, client_priority_hints: false, **sampling_options)
        # A directory, or a RequestLog that Server.listen made.
        @request_log = request_log.is_a?(RequestLog) ? request_log : RequestLog.new(request_log, hours: request_log_hours)
        @started_at = Time.now
        @max_request_seconds, @honor_parallel_tool_calls = max_request_seconds, honor_parallel_tool_calls
        @client_priority_hints = client_priority_hints
        @config, @plan = config, plan
        @live, @live_lock, @tally_lock = {}, Mutex.new, Mutex.new
        @gpu_retry, @retry_check, @retry_after = gpu_retry, retry_check, retry_after
        @service_lock, @load_lock, @service_changed = Mutex.new, Mutex.new, ConditionVariable.new
        @cache_disk_save, @shutdown_grace = cache_disk_save, shutdown_grace
        @stable_header = stable_header
        @api_key = Auth.key(api_key, api_key_file)
        @check_host, @allow_host, @model_alias, @sse_keepalive = check_host, allow_host, model_alias, sse_keepalive
        @replies = ReplyMemory.new
        @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
        @sampling_options = sampling_options
        @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
        @model = GGUF.new(path)
        gpus = gpu_index.is_a?(Array) ? gpu_index : [gpu_index]
        raise ArgumentError, 'expected distinct GPU indexes' if gpus.empty? || gpus.uniq.size != gpus.size
        raise ArgumentError, 'name each GPU by index' if gpus.size > 1 && !gpus.all?(Integer)
        slots, contexts = [parallel, context_size].map { |given| given.is_a?(Array) ? given : [given]*gpus.size }
        raise ArgumentError, 'expected slots and a context for each GPU' unless [slots.size, contexts.size] == [gpus.size]*2
        raise ArgumentError, 'parallel must be a positive integer' unless slots.all? { |n| n.is_a?(Integer) && n.positive? }
        raise ArgumentError, 'loop-quantum must be a positive integer' unless loop_quantum.nil? || (loop_quantum.is_a?(Integer) && loop_quantum.positive?)
        raise ArgumentError, 'quantum must be a positive integer' unless quantum.is_a?(Integer) && quantum.positive?
        # Like llama-server, the slots split the context between them.
        capacities = contexts.zip(slots).map { |context, count| context / count }
        # The most any request may hold. What its slot holds depends on the GPU
        # it gets (Replica#capacity).
        @capacity = capacities.max
        @quantum, @loop_quantum, @admin_token = quantum, loop_quantum || quantum, admin_token
        capacities.uniq.each { |capacity| Generation.validate_model(@model, capacity) } unless engine
        @name = model_id || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
        @draft = draft
        raise ArgumentError, 'draft-copy needs a drafter: add --draft FILE' if draft_copy && !draft
        @thinking_guard, @reasoning_budget, @answer_reserve = thinking_guard, reasoning_budget, answer_reserve
        @thinking_loop_detect, @tool_call_recovery = thinking_loop_detect, tool_call_recovery
        @guided_output, @guided_fallback = guided_output, guided_fallback
        raise ArgumentError, 'loop-on-request needs an adapter: add --looped FILE' if loop_context && !looped
        @looped = !!looped
        if stable_prefill && !engine && capacities.uniq.size > 1
          widths = capacities.map { |n| Qwen4.prefill_batch(n, model: @model, capacity: n, verifier: !!draft, looped: loop_context ? nil : looped) }
          warn 'citron: these slots read prompts in pieces of different widths, so --stable-prefill holds on each GPU but not between them' if widths.uniq.size > 1
        end
        if prefill_turn && !engine
          batches = capacities.map { |n| Plan.layout_options(@model, n, slots: 1, taps: draft && [], looped: looped, loop_context: loop_context)[:batch] }
          # Any other turn would cut the prompt into other pieces, which rounds
          # its logits differently.
          wrong = batches.find { |batch| (prefill_turn % batch).nonzero? }
          raise ArgumentError, "prefill-turn must be a multiple of #{wrong}, the pieces in which these slots read a prompt" if wrong
        end
        # The same on every GPU, so that a looped request may go to any.
        @loop_context = [loop_context, *capacities].min if loop_context
        @vocab = Vocab.open(path)
        @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
        # Longest first, the order in which llama.cpp matches them.
        @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
        @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
        end_ids
        @pieces, @reply_stats = Guided::Pieces.new(@vocab), ReplyStats.new
        @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
        multi = gpus.size > 1
        # Whether somebody wants so much used.
        sized = cache_ram || cache_limit
        cache_ram ||= multi ? DEFAULT_MULTI_GPU_CACHE_MIB : DEFAULT_CACHE_MIB
        cache_limit ||= multi ? [DEFAULT_MULTI_GPU_CACHE_LIMIT_MIB, cache_ram].max : cache_ram
        raise ArgumentError, 'cache-size-max must be at least cache-size' if cache_limit < cache_ram
        # Background copies make moves cheap for the GPU a conversation leaves.
        cache_sync = multi if cache_sync.nil?
        @store = SessionStore.new(ram_mib: cache_ram, max_mib: cache_limit, storage: cache_storage, park_thin: cache_park_thin)
        sessions = parked_sessions(cache_sessions, gpus.size, cache_limit, warn_below: sized ? cache_limit/2 : 0)
        @store.watch
        @store.stats.texts = CacheMiss::Texts.new if cache_explain_text
        if cache_disk
          raise ArgumentError, 'cache-disk needs --cache-storage ram' if cache_storage == :file
          @store.disk = DiskTier.new(cache_disk, max_mib: cache_disk_mib, ttl_hours: cache_disk_ttl,
                                     fingerprint: Server.disk_fingerprint(path, draft, looped, langfix))
          # GiB an hour of conversations evicted from RAM written to disk.
          @store.overflow = (cache_disk_overflow.to_f*1024**3).to_i
          warn format('citron: prompt cache disk tier at %s, %d entries from earlier runs', cache_disk, @store.disk.size)
        end
        engine ||= lambda do |_index, gpu, capacity, slots|
          PromptCache.new(@model,@vocab,capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu,sessions:sessions,
                          store:@store,images:@images,slots:slots,batched:batch_decode,draft_batch_min:draft_batch_min,
                          draft_batch_adapt:draft_batch_adapt,batch_speculate:batch_speculate,sync:cache_sync,
                          pins:pin_prefixes,share:share_prefixes,draft_window:stable_draft_window,
                          stable:(stable_prefill.is_a?(Integer) ? stable_prefill : (PromptCache::FINE_SPACING if stable_prefill)),
                          loop_context:@loop_context,loop_draft:loop_draft,protect:protect_siblings,draft_copy:draft_copy,
                          prefill_turn:prefill_turn,hold:hold_openings)
        end
        @replicas = gpus.each_with_index.map do |gpu, i|
          cache = engine.call(i, gpu, capacities[i], slots[i])
          idle = -> { cache.sync_step } if cache_sync
          # One GPU loads lazily on its first request, as before.
          Replica.new(i, cache, SlotScheduler.new(slots[i], quantum: quantum, name: multi ? "citron-gpu#{gpu}" : 'citron-gpu', idle: idle),
                      gpu_index: gpu, state: multi ? :loading : :ready, fail_after: gpu_fail_after, capacity: capacities[i])
        end
        @replicas.each { |replica| replica.on_failed = method(:settle) }
        @router = Router.new(@replicas, loop_queue: loop_queue)
        # The queue admits requests in order, one per slot, into the replica
        # the router picks; that replica's slot scheduler then gives the
        # admitted ones turns on its GPU.
        @scheduler = Scheduler.new(slots: slots, depth: queue_depth, age_limit: queue_age_limit, reserve: reserve_slots)
        @created = Time.now.to_i
        @loader = Thread.new { load_replicas } if multi
      end

      # The conversations the store may hold, whose limit is mib. sessions
      # counts per GPU, but the GPUs share the store. warn_below: say so if
      # typical ones would fill fewer MiB than this.
      def parked_sessions(sessions, gpus, mib, warn_below: 0)
        # Even the shortest conversation with its recurrent states takes
        # about MIN_SESSION_MIB: the bytes bind first.
        return mib / MIN_SESSION_MIB + 1 if sessions == :auto
        if sessions*gpus*TYPICAL_SESSION_MIB < warn_below
          warn format('citron: --cache-sessions %d keeps at most %d conversations, about %.0f of the %.0f GiB of --cache-size-max; ' \
                      'raise it, or set it to auto', sessions, sessions*gpus, sessions*gpus*TYPICAL_SESSION_MIB/1024.0, mib/1024.0)
        end
        sessions*gpus
      end

      # Older callers (and tests) set @cache and @slot_scheduler for one GPU.
      def replicas = @replicas ||= [Replica.new(0, @cache, @slot_scheduler)]
      def router = @router ||= Router.new(replicas)

      # Load one replica at a time, so that two model loads never compete for
      # host memory and disk; each serves requests as soon as it is ready.
      def load_replicas
        replicas.each do |replica|
          break if @closing
          load_lock.synchronize { replica.load }
          settle(replica) unless @closing
        end
      end

      def close
        @closing = true
        stop_retrying
        persist_cache
        replicas.each(&:close)
        [@loader, @retrier, *admin_tasks].compact.each(&:join)
        @store&.close
        @images&.close
        @request_log&.close
        Vocab.close(@vocab)
        warn format('citron: stopped in %.1f s', Profile.clock/1000 - @stop_started) if @stop_started
      end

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
      # Whether requests need a key.
      def key? = !!@api_key

      # Write the resident conversations, then the parked ones and pins, to
      # the disk tier before the replicas close (--cache-disk).
      def persist_cache
        disk = @store&.disk or return
        started = Profile.clock
        deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + (@cache_disk_save || DISK_SHUTDOWN_SECONDS)
        # What is being drained may still hold conversations.
        written = replicas.select { |r| r.ready? || (r.draining? && !r.residents.empty?) }.sum { |replica| replica.persist(disk, deadline) }
        written += @store.persist(deadline)
        warn format('citron: wrote %d prompt cache entries to %s in %.1f s', written, disk.dir, (Profile.clock-started)/1000)
      rescue StandardError => e
        warn "citron: could not write the prompt cache to disk: #{e.message}"
      end
    end
  end
end
