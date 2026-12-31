require 'digest'
require 'json'
require 'securerandom'
require 'stringio'
require_relative '../chat'
require_relative '../errors'
require_relative '../guided/request'
require_relative '../prompt_cache'
require_relative '../router'
require_relative '../scheduler'
require_relative '../timings'
require_relative 'encoders/chat_completions'
require_relative 'encoders/completions'
require_relative 'priority'

module Citron
  class Server
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze
    # Marks prefill progress among the fields a generation emits.
    PROGRESS = Object.new.freeze

    # A loop_passes that this server cannot serve, or not now. Never answered
    # with another number of passes: the caller chose, and compares.
    class LoopRefused < StandardError
      attr_reader :status, :code
      def initialize(message, code, status = 400)
        super(message)
        @status, @code = status, code
      end
    end

    # A request ready to run (Completion#parse).
    #   conversation  its Chat, nil for a bare prompt
    #   ids, sampling, limit   what to generate from, how, and how many tokens
    #   key           its prompt_cache_key, or nil
    #   header        a fingerprint of what leads the prompt; only explains
    #                 cache misses
    #   loops         passes for this request alone, 1 where the server chooses
    #   options       reuse, seed, stops, effort, thinking (whether the reply
    #                 opens with reasoning), budget (of reasoning tokens) and
    #                 passes; tokenize_ms for the log; control (Control) and
    #                 guided (Guided::Request), where the request has them;
    #                 single_call, to end the reply after a tool call;
    #                 and for the encoder timings_per_token, return_progress
    #                 and include_usage
    #   extensions    citron's own request fields
    #   priority      its place in line (Scheduler::PRIORITIES)
    #   call          its Call, if it came over HTTP
    #   cache         more arguments of PromptCache#generate
    #   need          the tokens of a slot that would do for prompt and reply
    #   steered       gives budget and sampling for another limit, where the
    #                 slot has less room than the largest one
    Job = Struct.new(:id, :call, :conversation, :ids, :sampling, :limit, :stream, :key, :header, :loops, :options, :extensions, :cache,
                     :need, :steered, :priority, keyword_init: true)

    # Whether the budget ended the reasoning: past the budget, every token
    # of the thinking block (its </think> counted) was forced.
    def self.budget_ended?(budget, usage)
      reasoning = usage.dig(:completion_tokens_details, :reasoning_tokens) || 0
      !!budget && reasoning > budget
    end

    # A completion request: its fields, its place in line, its replica, and the
    # response and log record it ends in.
    module Completion
      private

      # chat: whether data is a /v1/chat/completions request; otherwise it is
      # a /v1/completions one. call: what Http#handle knows of it.
      def completion(req, res, data, chat, call = open_call(req, chat ? 'chatcmpl' : 'cmpl'))
        serve(req, res, data, call, (chat ? Encoders::ChatCompletions : Encoders::Completions).new(@name), chat: chat)
      end

      # Run a request in the form of /v1/chat/completions (or, without chat,
      # /v1/completions) and answer it with encoder. names: what the API that
      # the client used calls some of its fields, for the errors.
      def serve(req, res, data, call, encoder, names = {}, chat: true)
        call.key = data['prompt_cache_key'] if data['prompt_cache_key'].is_a?(String)
        job = parse(data, chat, req)
        job.id, job.call = call.id, call
        call.parse_ms = ((monotonic - call.at) * 1000).round
        call.prompt_tokens, call.key, call.stream = job.ids.size, job.key, job.stream
        # The reply may come back in the next request's history.
        job.options[:keep_tokens] = true if encoder.remembers?
        launch(job, encoder, req, res)
      rescue RequestError => e
        ours, theirs = names.find { |name, _| e.param.to_s.start_with?(name) }
        raise unless ours
        raise RequestError.new(e.message.gsub(ours, theirs), code: e.code, param: e.param.sub(ours, theirs), status: e.status, **e.details)
      end

      # Check a request and work out what to generate. headers: anything that
      # gives a request header by name. Nothing is queued or remembered yet,
      # so a caller may also stop here, such as to count tokens.
      def parse(data, chat, headers)
        # Many clients send null for a field they leave unset.
        data = data.compact
        refuse_unsupported(data, guided: chat && @guided_output)
        flag = lambda do |name, default|
          data.fetch(name, default).tap { |v| raise RequestError, "#{name} must be boolean" unless [true,false].include?(v) }
        end
        stream = flag.('stream', false)
        reply = {timings_per_token: flag.('timings_per_token', false), return_progress: flag.('return_progress', false)}
        passes = requested_passes(data)
        # Several passes for this request alone, in one of the looped places.
        loops = @loop_context ? passes : 1
        key = data.fetch('prompt_cache_key') { headers['x-conversation-id'] }
        raise RequestError, 'prompt_cache_key must be a string' unless key.nil? || key.is_a?(String)
        effort, header_effort = efforts(data, PromptCache.loop_key(key, loops)) if chat
        sampling = Sampling.new(reasoning: effort, header_effort: header_effort, draft: @draft, **@sampling_options.merge(sampling_fields(data)))
        conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), keep_tools: stable_header?) if chat
        conversation.answer_schema = Guided::Request.schema(data['response_format']) if chat && @guided_output
        text = chat ? conversation.prompt(sampling) : data['prompt']
        raise RequestError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
        ids = chat ? Chat.tokens(@vocab, @specials, text, conversation.kept) : Vocab.tokens(@vocab, text)
        tokenize_ms = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond) - started
        ids = with_images(ids, conversation.images) if chat
        extensions = extensions(data)
        priority = Priority.asked(data, headers, hints: @client_priority_hints) || 'normal'
        # Ignored without --honor-parallel-tool-calls, as it always was.
        single = @honor_parallel_tool_calls && !flag.('parallel_tool_calls', true)
        pin = extensions['cache_pin']
        parts = prompt_parts(conversation) if chat
        if pin
          asked, pin = pin, pin_position(ids, parts, pin)
          # Nothing after a number of tokens is read, pinned or not.
          ids = ids.first(pin+1) unless asked == true
        end
        limit = token_limit(data, ids, passes, loops, pin)
        thinking = chat && effort != 'off'
        control = Control.new if thinking
        guided = guided_output(data['response_format'], conversation) if chat && @guided_output
        plain = sampling
        steered = lambda do |limit|
          budget = reasoning_budget(data)
          budget = room_to_answer(budget, limit) if thinking && @thinking_guard && limit.positive?
          [budget, steer(plain, data, conversation, budget, control, guided)]
        end
        budget, sampling = steered.call(limit)
        # Without --seed or a seed in the request, each request samples with its own.
        seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
        raise RequestError, 'seed must be an integer' unless seed.is_a?(Integer)
        stops = data['stop'] || []
        stops = [stops] if stops.is_a?(String)
        raise RequestError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
        stream_options = data.fetch('stream_options', {})
        raise RequestError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)
        Job.new(id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", conversation: conversation, ids: ids, sampling: sampling,
                limit: limit, stream: stream, key: key,
                # A request that changes these shares no prefix with the previous one.
                header: ([sampling.header_effort, conversation.tools].hash if chat),
                loops: loops, extensions: extensions, priority: priority, need: (tokens_needed(data, ids, limit) if loops == 1), steered: steered,
                cache: {parts: parts, pin: pin || nil}.compact,
                options: {**reply, include_usage: stream_options['include_usage'], reuse: flag.('cache_prompt', true), seed: seed, stops: stops,
                          effort: effort, thinking: thinking, budget: budget, passes: passes, control: control, guided: guided,
                          single_call: single,
                          tokenize_ms: tokenize_ms.round(2)})
      end

      # Queue job, generate its reply on the replica it gets and write it
      # with encoder.
      def launch(job, encoder, req, res)
        remember_header(PromptCache.loop_key(job.key, job.loops), job.sampling.header_effort) if job.conversation && job.options[:reuse]
        timings = Timings.new
        timings.arrived(job.call.at * 1000) if job.call
        # Take a place in line before any response starts, so a full queue is a 503.
        if job.loops > 1
          place = router.admit_loop
          raise Scheduler::Unavailable, 'no GPU is available' if place.nil? && router.loop_slots.zero?
          raise LoopRefused.new('every GPU already has a request with several passes; retry later', 'loop_busy', 503) unless place
        end
        begin
          routing = routing_of(job)
          router.check(routing)
          ticket = @scheduler.enqueue(passable: job.loops > 1 || router.picky?(routing), priority: job.priority)
        rescue StandardError
          router.end_loop(place) if place
          raise
        end
        timings.enqueued(ticket.enqueued_at)
        socket = req.instance_variable_get(:@socket) if req.instance_variable_defined?(:@socket)
        # Polled on this thread while the request waits for anything.
        silence = @sse_keepalive || encoder.class::KEEPALIVE
        gone = -> { Server.disconnected?(socket) || (job.stream && !encoder.keep_alive(silence)) }
        run = ->(on_position = nil) { generate(job, encoder, timings, ticket, place, gone, on_position) }
        begin
          job.stream ? stream_response(res, job, encoder, timings, ticket, run) : complete_response(res, job, encoder, run)
        rescue Exception
          ticket.cancel
          router.end_loop(place) if place
          raise
        end
      end

      # Wait for a slot and generate the reply there, giving encoder its
      # events on this thread. Returns what Encoder#finish takes.
      #
      # A request that loses its GPU before the client got any of the reply
      # (Replica.fault?, or another request's failure reset it) goes to the
      # front of the line and runs once more, on another GPU if there is one.
      def generate(job, encoder, timings, ticket, place, gone, on_position)
        entry = {id: job.id, started: Time.now.to_f, key: key_name(job.key),
                 effort: job.options[:effort], stream: job.stream, prompt_tokens: job.ids.size, limit: job.limit, timings: timings,
                 loop_passes: job.options[:passes], openings: openings(job.ids), tokenize_ms: job.options[:tokenize_ms]}
        entry.merge!({client_id: job.call.client_id, label: job.call.label}.compact) if job.call
        entry[:priority] = job.priority unless job.priority == 'normal'
        # Shown on the dashboard while it runs; logged when it ends.
        track(entry)
        job.call&.tracked = true
        expose_control(job)
        router.start_loop(place) if place
        # Prefill progress is written by the requesting thread, like tokens.
        report = timings.on_progress
        failure = lost = failed_on = nil
        begin
          run = Attempt.new(job, timings, ticket, place, entry, lost, false, nil, failed_on)
          run_once(run, encoder, report, gone, on_position)
        rescue StandardError => e
          raise unless lost.nil? && (cause = rerun_cause(e, run))
          lost = run.replica
          failed_on = lost if e.is_a?(GpuError)
          warn "citron: #{job.id} runs again: #{cause == 'gpu_reset' ? e.message : e.full_message}"
          ticket = @scheduler.requeue(ticket)
          count_requeue(cause)
          # Nothing of the lost run counts, whatever it had generated, but its time.
          timings = timings.again
          live_lock.synchronize { entry.merge!(timings: timings, requeued: cause) }
          encoder.start(job) unless job.stream
          retry
        end
      rescue Exception => e
        failure = e
        raise
      ensure
        ticket.cancel
        router.end_loop(place) if place
        hide_control(job)
        untrack(entry, failure)
      end

      # One run of a request on a GPU. avoid: the replica that an earlier run
      # was lost on; replica: the one this run got; delivered: whether the
      # client may have got a part of the reply, or its connection failed.
      # failed_on: avoid, if this request itself met the GPU's error there.
      Attempt = Struct.new(:job, :timings, :ticket, :place, :entry, :avoid, :delivered, :replica, :failed_on)

      # Why a request that failed with error may run again, or nil.
      def rerun_cause(error, run)
        return if run.delivered || run.entry[:logged] || run.replica.nil? || @closing
        return 'gpu_reset' if error.is_a?(PromptCache::Stale)
        return unless Replica.fault?(error)
        # The same GPU would only fail to load the model again.
        return if error.is_a?(Replica::PrepareFailed) && !another_than(run.replica, routing_of(run.job))
        'gpu_failure'
      end

      def another_than(replica, routing) = router.other?(replica.index, routing)

      # What the router is told of job. chain: with what it finds a
      # conversation by its text.
      def routing_of(job, chain = nil)
        Router::Request.new(PromptCache.loop_key(job.key, job.loops), chain, job.options[:reuse], job.loops, job.ids.size, job.need)
      end

      # job as a slot of capacity tokens runs it.
      def fit_to_slot(job, capacity)
        room = capacity && capacity - job.ids.size
        return job if room.nil? || job.loops > 1 || job.limit <= room
        budget, sampling = job.steered.call(room)
        job.dup.tap { |fitted| fitted.limit, fitted.sampling, fitted.options = room, sampling, job.options.merge(budget: budget) }
      end

      def run_once(run, encoder, report, gone, on_position)
        job, place, entry = run.job, run.place, run.entry
        routing = routing_of(job, (PromptCache.chain(job.ids) if replicas.size > 1 && job.options[:reuse]))
        plan = nil
        # Called while the queue is locked: a plan it returns is always taken.
        choose = lambda do |free|
          free = free.reject { |index, _| index == run.avoid.index } if run.avoid && another_than(run.avoid, routing)
          plan = router.plan(free, routing) or next
          router.claim_home(plan)
          router.begin_loop(place, plan.replica) if place
          plan.replica
        end
        run.ticket.run(cancelled: gone, on_position: on_position, choose: choose) do |group|
          run.timings.granted(run.ticket.wait_ms)
          run.replica = replica = replicas.fetch(group)
          entry[:gpu] = replica.label if replicas.size > 1
          job = fit_to_slot(job, replica.capacity)
          entry[:limit] = job.limit
          # The conversation sits idle on a busier GPU: park it in the shared
          # store there, so that this one resumes it instead of prefilling.
          run.timings.moving { replicas.fetch(plan.move_from).release(plan.slot, plan.key, plan.size) } if plan.move_from
          # Timings are read where they change, on the GPU thread. Progress
          # events carry no timings, so now is optional.
          deliver = lambda do |field, value, now = nil|
            if field.equal?(PROGRESS)
              begin
                report.call(value)
              rescue StandardError
                run.delivered = true
                raise
              end
            else
              # A whole reply is only sent once it is finished.
              run.delivered = job.stream
              encoder.event(field, value, now)
            end
          end
          work = lambda do |pause, out|
            # From its first report on, the replica knows the slot as busy.
            run.timings.on_progress = lambda do |fields|
              router.release_home(plan)
              out.call(PROGRESS, fields) if report
            end
            generate_on(replica, job, run.timings, run.ticket, entry, pause, out)
          end
          replica.run(job.sampling, job.ids, work, cancelled: gone, meter: run.timings, failed_on: run.failed_on, &deliver)
        ensure
          # Before the slot is free, and those that wait for either look.
          router.leave_loop(place) if place
        end
      ensure
        router.release_home(plan) if plan
      end

      # The part of a request that runs on replica's GPU thread: the reply,
      # then its statistics and log line.
      def generate_on(replica, job, timings, ticket, entry, pause, out)
        options = job.options
        reply = timings.reply = Reply.new
        reply.tokens = [] if options[:keep_tokens]
        options[:guided]&.report&.reset
        deadline = monotonic + @max_request_seconds if @max_request_seconds
        reason, usage = run_completion(timings, job.ids, job.limit, options[:seed], job.sampling, options[:stops], job.conversation,
                                       options[:thinking], options[:reuse], job.key, pause, cache: replica.cache, header: job.header,
                                       loops: job.loops, guided: options[:guided], deadline: deadline, single_call: options[:single_call], cache_options: job.cache || {}) { |field,value| out.call(field, value, (timings.to_h if options[:timings_per_token])) }
        reply_stats.add(reply, timings.draft_tally)
        if (failure = options[:guided]&.report&.failed)
          warn "citron #{job.id}: guided output failed: #{failure}"
          raise RequestError.new('the model gave no continuation that the requested format allows', code: 'guided_output_failed', status: 500)
        end
        account = timings.account
        stats = timings.to_h.merge(queue_ms: ticket.wait_ms, **account.slice(*TIMING_FIELDS).transform_values { |v| tenths(v) })
        stats[:gpu] = replica.gpu_index if replicas.size > 1
        stats[:loop_passes] = options[:passes]
        ended = Server.budget_ended?(options[:budget], usage)
        record_generation(stats, usage, ended)
        own = {guided: reply.guided_to_h, deadline: reply.deadline}.compact
        stats[:citron] = own unless own.empty?
        entry[:logged] = log_request(entry, reason, usage, stats, ended, account)
        warn request_line(job.id, replicas.size > 1 ? replica.label : nil, ticket.wait_ms, stats, timings, job.key, options[:effort],
                          usage, job.ids, ended)
        [reason, usage, stats, reply]
      end

      # Which message each token of the prompt belongs to, to explain a cache
      # miss; nil for a vocabulary without the token that starts a message.
      def prompt_parts(conversation)
        marker = (@message_start ||= @specials.find { |_, text, _| text == '<|im_start|>' }&.first) or return
        CacheMiss::Parts.new(marker, conversation.messages) { |ids| prompt_text(ids) }
      end

      # The text of a few prompt tokens, special ones by name; negative ones
      # stand for an image.
      def prompt_text(ids)
        named = (@special_texts ||= @specials.to_h { |id, text, _| [id, text] })
        ids.map { |id| (named[id] || (id.negative? ? '' : Vocab.piece(@vocab, id))).b }.join.force_encoding(Encoding::UTF_8).scrub
      end

      # The sampling parameters that a request sets.
      def sampling_fields(data)
        fields = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
        fields[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
        raise RequestError, 'sampling parameters must be numeric' unless fields.values.all? { |v| v.is_a?(Numeric) }
        raise RequestError, 'top_k must be an integer' if fields.key?(:top_k) && !fields[:top_k].is_a?(Integer)
        # As llama.cpp reads it, 0 or less means no limit; the most candidates
        # the graphs return is the nearest to that.
        fields[:top_k] = Sampling::MAX_TOP_K if fields.key?(:top_k) && !fields[:top_k].between?(1, Sampling::MAX_TOP_K)
        fields
      end

      # The most tokens the reply may have: what the request asks for, within
      # the room its prompt leaves. pin: citron.cache_pin, which only reads
      # the prompt.
      def token_limit(data, ids, passes, loops, pin = false)
        if loops > 1 && ids.length >= @loop_context
          raise LoopRefused.new("prompt has #{ids.length} tokens; with loop_passes #{passes} a request may hold #{@loop_context}", 'loop_context_exceeded')
        end
        room = (loops > 1 ? @loop_context : @capacity) - ids.length
        unless room.positive?
          # Clients that shorten the conversation and retry look for the code,
          # or for the words at the end.
          raise RequestError.new("prompt has #{ids.length} tokens with a context size of #{@capacity} (Prompt is too long)",
                                 code: 'context_length_exceeded', prompt_tokens: ids.length, context_size: @capacity)
        end
        pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
        limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
        limit = room if limit == -1 && !data.key?('max_completion_tokens')
        if pin
          raise RequestError.new('citron.cache_pin needs n_predict or max_tokens 0', param: 'citron.cache_pin') unless limit == 0
          return limit
        end
        raise RequestError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
        [room, limit].min
      end

      # The tokens that a slot should hold for a request with this limit: all
      # of them if the client set it, or else those of a usual reply, since
      # the limit is then only what room there is.
      def tokens_needed(data, ids, limit)
        asked = %w[max_completion_tokens max_tokens n_predict].any? { |name| data.key?(name) && data[name] != -1 }
        ids.length + (asked ? limit : [limit, Router::REPLY_ROOM].min).clamp(1..)
      end

      # Fields that ask for something this server cannot do. Each error names
      # its field, for clients that retry without the one refused.
      # guided: whether response_format may ask for JSON (--guided-output).
      def refuse_unsupported(data, guided: false)
        refuse = ->(param, message) { raise RequestError.new(message, code: 'unsupported_parameter', param: param) }
        refuse.('n', 'only one choice is supported') unless data.fetch('n',1) == 1
        field = %w[logprobs logit_bias echo suffix].find { |name| data[name] && data[name] != {} }
        refuse.(field, 'log probabilities, logit bias, echo and suffix are unsupported') if field
        field = 'continue_final_message' if data['continue_final_message']
        field ||= 'add_generation_prompt' if data['add_generation_prompt'] == false
        refuse.(field, 'continuing a partial assistant message is unsupported') if field
        format = data['response_format']
        if format && format != {'type'=>'text'} && !(guided && format.is_a?(Hash) && %w[text json_object json_schema].include?(format['type']))
          refuse.('response_format', 'only text output is supported')
        end
        refuse.('frequency_penalty', 'frequency_penalty is unsupported') unless data.fetch('frequency_penalty',0) == 0
      end

      # How many passes a request asks for, by default one where it may choose.
      def requested_passes(data)
        passes = data.fetch('loop_passes', loop_passes.first)
        raise RequestError, 'loop_passes must be an integer' unless passes.is_a?(Integer)
        return passes if loop_passes.include?(passes)
        hint = passes == Qwen4Verifier::LOOPS && !@looped ? ' (start it with --looped FILE --loop-on-request)' : ''
        raise LoopRefused.new("this server runs loop_passes #{loop_passes.join(' or ')}, not #{passes}#{hint}", 'loop_unsupported')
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
          elsif effort != prior && (rank = Sampling::EFFORTS.index(effort)) && Sampling::EFFORTS.index(prior) > rank && reasoning_budget(data)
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
      # </think> are forced, so that the reply still answers. budget: that
      # number, control (a Control) and guided (a Guided::Request) of the
      # request, or nil.
      def steer(sampling, data, conversation, budget, control, guided)
        message = data.fetch('reasoning_budget_message', nil) || ''
        raise RequestError, 'reasoning_budget_message must be a string' unless message.is_a?(String)
        budget_ids = (message.empty? ? [] : Vocab.tokens(@vocab, message, false, false)) + [@end_thinking] if budget || control
        answer_ids = banned = nil
        if conversation&.call_required? && @tool_start
          name = conversation.forced_function
          answer_ids = [@tool_start] + (name ? Vocab.tokens(@vocab, "\n<function=#{name}>\n", false, false) : [])
        elsif conversation && !conversation.callable? && !conversation.tools.empty? && @tool_start
          banned = [@tool_start]
        end
        guard = end_ids if control && (@thinking_guard || guided&.answer_needed?)
        sampling.steer(budget: budget, budget_ids: budget_ids, answer_ids: answer_ids, banned: banned, control: control, guard: guard,
                       call_end: (@tool_end if conversation&.callable?), watch: !control.nil? && @thinking_loop_detect == 'act', guide: guided&.guide)
      end

      # Tokens that end a reply, <|im_end|> first.
      def end_ids
        @end_ids ||= @specials.select { |id, _, _| Vocab.eog?(@vocab, id) }.sort_by { |_, text, _| text == '<|im_end|>' ? 0 : 1 }.map(&:first)
      end

      # What response_format and the tools ask for (Guided::Request), or nil.
      def guided_output(format, conversation)
        Guided::Request.build(format, conversation, pieces: @pieces ||= Guided::Pieces.new(@vocab), ends: end_ids, call_start: @tool_start,
                              call_end: @tool_end, relax: @guided_fallback == 'relax')
      end

      # With --thinking-guard, the reasoning leaves --answer-reserve tokens of
      # the reply's limit to the answer, or half of a small limit.
      def room_to_answer(budget, limit)
        most = limit - [@answer_reserve || DEFAULT_ANSWER_RESERVE, limit / 2].min
        budget ? [budget, most].min : most
      end

      def reasoning_budget(data)
        budget = data.fetch('reasoning_budget_tokens') { data.fetch('thinking_budget_tokens', @reasoning_budget) }
        budget = nil if budget == -1
        unless budget.nil? || (budget.is_a?(Integer) && budget >= 0)
          raise RequestError, 'reasoning_budget_tokens must be -1 or a nonnegative integer'
        end
        budget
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

      # run: Completion#generate, ready to call.
      def stream_response(res, job, encoder, timings, ticket, run)
        res['Content-Type'] = 'text/event-stream'
        res['Cache-Control'] = 'no-cache'
        res.chunked = true
        res.body = proc do |socket|
          encoder.out = socket
          encoder.start(job)
          # With return_progress, report prefill progress as llama-server does.
          progress = job.options[:return_progress]
          # A request that lost its GPU starts over: its client hears of it again
          # once it is past what the first run read.
          shown = 0
          timings.on_progress = lambda do |fields|
            encoder.progress(prompt_progress: fields) if fields[:processed] >= shown
            shown = [shown, fields[:processed]].max
          end if progress
          # Report the place in line while queued. With return_progress this is
          # an event that clients can show; otherwise a comment, which also
          # detects a closed connection early.
          on_position = ->(ahead) { progress ? encoder.progress(queue_position: ahead) : encoder.keepalive("queued #{ahead}") }
          encoder.finish(*run.call(on_position))
        rescue Errno::EPIPE, Errno::ECONNRESET, IOError, Scheduler::Cancelled, PromptCache::Cancelled
          # Closing the browser stream unwinds the active GPU request or leaves the queue.
          stream_error(encoder, Scheduler::Closed.new) if @closing
        rescue Scheduler::Full, PromptCache::Stale, RequestError => e
          # The server stops, no GPU is left, this one was reset, or the reply
          # could not keep its format.
          stream_error(encoder, e)
        rescue StandardError => e
          warn "citron: #{job.id}: #{e.full_message}"
          stream_error(encoder, e)
        ensure
          # WEBrick may never call the body when the client is already gone.
          ticket.cancel
        end
      end

      # Tell a streaming client, if it is still there, that its request failed.
      def stream_error(encoder, error)
        encoder.error(error)
      rescue StandardError
        nil
      end

      def complete_response(res, job, encoder, run)
        encoder.out = body = StringIO.new(+'')
        encoder.start(job)
        encoder.finish(*run.call)
        res.body = body.string
      end

      def track(entry)
        entry[:started] = Time.now.to_f
        # How long ago it arrived, a run that lost its GPU and all else included.
        entry[:arrived] = entry[:started] - entry[:timings].account[:duration_ms]/1000
        live_lock.synchronize { (@live ||= {})[entry[:id]] = entry }
      end

      # A request that ended without a reply is logged too, with its status.
      def untrack(entry, error)
        live_lock.synchronize { @live.delete(entry[:id]) }
        return if entry[:logged]
        refusal = refusal_of(error)
        count_refusal(refusal) if refusal
        status = case error
                 when nil then 'ok'
                 when Scheduler::Closed then 'shutdown'
                 when Scheduler::Full then 'refused'
                 when Scheduler::Cancelled, PromptCache::Cancelled, Errno::EPIPE, Errno::ECONNRESET, IOError
                   @closing ? 'shutdown' : 'cancelled'
                 when PromptCache::Stale then 'reset'
                 else 'error'
                 end
        timings = entry[:timings]
        log_request(entry, nil, nil, timings.started? ? timings.to_h : {}, false, timings.account, status: status, refusal: refusal, http: (503 if refusal))
      rescue StandardError
        nil
      end

      # Fields of TimeAccount#account that a reply's timings have too; the
      # others stand there under llama-server's names, or are for the log.
      TIMING_FIELDS = %i[parse_ms lost_ms move_ms gpu_wait_ms setup_ms setup_path setup_bytes prefill_own_ms decode_own_ms tail_ms
                         blocked_setup_ms blocked_prefill_ms blocked_decode_ms ttft_ms ttfc_ms stalls stall_n stalled_ms slot rows_mean context_peak].freeze

      # Times and means to one decimal, which is finer than they are worth.
      def tenths(value)
        case value
        when Float then value.round(1)
        when Array then value.map { |v| tenths(v) }
        else value
        end
      end

      # One record per request for the dashboard and the 24 h log.
      # account: TimeAccount#account when it ended. outcome: more fields, of a
      # request that did not end well.
      def log_request(entry, reason, usage, stats, ended, account = entry[:timings].account, status: 'ok', **outcome)
        reasoning = usage&.dig(:completion_tokens_details, :reasoning_tokens)
        # A prompt that was not read to its end counts whole all the same.
        prompt = entry[:timings].prompt_read? ? stats[:cache_n].to_i + stats[:prompt_n].to_i : 0
        cache = entry[:timings].cache_outcome
        time = account.transform_values { |v| tenths(v) }
        record = {v: RequestLog::VERSION, arrived: entry[:arrived]&.round(3), label: entry[:label], priority: entry[:priority], id: entry[:id], client_id: entry[:client_id], status: status, **outcome, requeued: entry[:requeued], finish_reason: reason, gpu: entry[:gpu], key: entry[:key], effort: entry[:effort],
                  stream: entry[:stream], duration_ms: account[:duration_ms].round,
                  queue_ms: account[:queue_ms].round, prompt_tokens: prompt.positive? ? prompt : entry[:prompt_tokens],
                  cached_tokens: stats[:cache_n].to_i, prefill_tokens: stats[:prompt_n].to_i,
                  prefill_ms: account[:prefill_ms].round, prefill_per_second: stats[:prompt_per_second].to_f.round(1),
                  generated_tokens: stats[:predicted_n].to_i, reasoning_tokens: reasoning, budget_ended: ended || nil,
                  decode_ms: account[:decode_ms].round, decode_per_second: stats[:predicted_per_second].to_f.round(1),
                  cache_path: stats[:cache_path], cache_reason: stats[:cache_reason], cache_diverged_at: stats[:cache_diverged_at],
                  cache_restored_at: stats[:cache_restored_at], cache_part: stats[:cache_part], cache_cause: stats[:cache_cause],
                  cache_lost_tokens: stats[:cache_lost_tokens], cache_held_ms: stats[:cache_held_ms]&.round, history_tokens: cache&.history, discarded_tokens: cache&.discarded,
                  openings: (entry[:openings] unless entry[:openings].to_h.empty?), tokenize_ms: entry[:tokenize_ms], draft_n: stats[:draft_n], draft_accepted: stats[:draft_n_accepted],
                  draft_batched_n: stats[:draft_batched_n], loop_passes: (entry[:loop_passes] if entry[:loop_passes].to_i > 1),
                  **time.except(:duration_ms, :queue_ms, :prefill_ms, :decode_ms), **reply_fields(entry[:timings])}.compact
        request_log.add(record)
        count_request(record, account, entry[:timings].stalls)
        true
      rescue StandardError
        false
      end

      # The record is written: whatever goes wrong here must not repeat it.
      def count_request(...)
        metrics.request(...)
      rescue StandardError => e
        warn "citron: could not count a request: #{e.message}"
      end

      # What the reply held and what became of its drafts.
      def reply_fields(timings)
        tally = timings.draft_tally
        {**(timings.reply&.log_fields || {}), draft_by_pos: tally.by_position,
         **(tally.copied.positive? ? {draft_copy_n: tally.copied, draft_copy_accepted: tally.copies_accepted} : {})}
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

      def openings(ids)
        OPENINGS.select { |n| ids.size > n }.to_h { |n| ["#{n / 1024}k", Digest::SHA256.hexdigest(ids[0, n].pack('l<*'))[0, 8]] }
      end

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
        shared = openings(ids).flatten
        notes << "opening #{shared.join(' ')}" unless shared.empty?
        notes.empty? ? line : "#{line}; #{notes.join(', ')}"
      end
    end
  end
end
