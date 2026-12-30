require 'digest'
require 'json'
require 'securerandom'
require_relative '../chat'
require_relative '../errors'
require_relative '../prompt_cache'
require_relative '../scheduler'
require_relative '../timings'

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
    end
  end
end
