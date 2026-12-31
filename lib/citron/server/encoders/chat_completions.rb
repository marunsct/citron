require 'json'
require_relative '../../prompt_cache'
require_relative '../../router'
require_relative '../../scheduler'

module Citron
  class Server
    # An encoder writes one reply in the format of one API. The server calls
    # it on the request's own thread (Completion#launch):
    #
    #   start(job)                    first; the request has its place in line
    #   event(kind, value, timings)   :reasoning_content or :content with a
    #                                 piece of text, :tool_calls with an array
    #                                 of calls (each with its :index); timings
    #                                 are the request's so far
    #   finish(reason, usage, stats)  the reply is whole
    #
    # and for a streamed reply (job.stream) also:
    #
    #   progress(info)                {queue_position: n} or {prompt_progress:
    #                                 {...}}, if the request asked for either
    #   keepalive(note)               something clients skip, while they wait
    #   error(e)                      instead of finish; e is Scheduler::Closed
    #                                 when the server is shutting down
    #
    # A request that lost its GPU before any of its reply was sent runs again:
    # start is called once more, but for a streamed reply, which has begun.
    #
    # A reply that is not streamed fails before anything was sent, so
    # Http#handle answers for it. An encoder writes to out: the client's
    # socket, or a buffer that becomes the body.
    module Encoders
      # POST /v1/chat/completions.
      class ChatCompletions
        attr_writer :out

        def initialize(model)
          @model, @created = model, Time.now.to_i
        end

        def start(job)
          @stream, @options = job.stream, job.options
          @base = {id: job.id, model: @model, created: @created, object: object}
          @stream ? open_stream : @message = {role: 'assistant', content: +''}
        end

        def event(kind, value, timings = nil)
          return chunk(kind, value, nil, @options[:timings_per_token] && timings) if @stream
          if kind == :tool_calls
            (@message[kind] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
          else
            (@message[kind] ||= +'') << value
          end
        end

        def progress(info)
          send_event(@base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], **info))
        end

        # An SSE comment.
        def keepalive(note = 'keep-alive') = @out.write(": #{note}\n\n")

        def finish(reason, usage, stats)
          # Fields of citron's own stand beside the timings, not in them.
          own = stats.slice(:citron)
          stats = stats.except(:citron) unless own.empty?
          unless @stream
            choices = [whole.merge(index: 0, finish_reason: reason)]
            return @out.write(JSON.generate(@base.merge(choices: choices, usage: usage, timings: stats, **own)))
          end
          chunk(nil, nil, reason, stats, own)
          send_event(@base.merge(choices: [], usage: usage, timings: stats)) if @options[:include_usage]
          done
        end

        def error(e)
          error = case e
                  when Scheduler::Closed then {type: 'server_error', code: 'shutting_down', message: 'The server is shutting down'}
                  when Router::NoRoom then {type: 'server_error', code: 'unavailable', message: e.message}
                  when Scheduler::Unavailable then {type: 'server_error', code: 'unavailable', message: 'No GPU is in service'}
                  when PromptCache::Stale then {type: 'server_error', code: 'gpu_reset', message: 'The GPU was reset; retry the request'}
                  # Found only while generating, such as guided_output_failed.
                  when RequestError then {type: 'server_error', code: e.code, message: e.message}
                  else {type: 'server_error', message: 'Inference failed'}
                  end
          send_event(error: error)
          done
        end

        private

        def object = @stream ? 'chat.completion.chunk' : 'chat.completion'

        # The first chunk only says whose turn it is.
        def open_stream = chunk(:role, 'assistant')

        # The part of a choice that carries a piece of the reply, or none.
        def choice(kind = nil, value = nil) = {delta: kind ? {kind=>value} : {}}

        # The part of a choice that carries the whole reply.
        def whole
          @message[:content] = nil if @message[:tool_calls] && @message[:content].empty?
          {message: @message}
        end

        def chunk(kind, value, reason = nil, timings = nil, own = {})
          event = @base.merge(choices: [choice(kind, value).merge(index: 0, finish_reason: reason)])
          event[:timings] = timings if timings
          event.merge!(own)
          send_event(event)
        end

        def send_event(event) = @out.write("data: #{JSON.generate(event)}\n\n")
        def done = @out.write("data: [DONE]\n\n")
      end
    end
  end
end
