require 'base64'
require 'json'
require_relative 'encoder'
require_relative '../transcript'

module Citron
  class Server
    module Encoders
      # POST /v1/messages. A reply is a list of blocks: its thinking, its text
      # and its calls. A stream opens each, adds to it and closes it before the
      # next.
      class Messages < Encoder
        # Claude Code gives up on a stream that is silent for 300 seconds.
        KEEPALIVE = 15
        # A thinking block is signed, by which Anthropic's API knows it again.
        # Here the text itself comes back, so the signature only has to be
        # there; where the client asked not to get the text, it holds it.
        SIGNATURE = 'citron'.freeze

        def self.sign(text) = "#{SIGNATURE}:#{Base64.strict_encode64(text)}"

        # The thinking in a signature of #sign, or ''.
        def self.unsign(signature)
          return '' unless signature.is_a?(String) && signature.start_with?("#{SIGNATURE}:")
          Base64.decode64(signature.delete_prefix("#{SIGNATURE}:")).force_encoding(Encoding::UTF_8).scrub
        end

        # memory: the ReplyMemory. omit: leave the text of the thinking out.
        def initialize(model, memory: nil, omit: false)
          @model, @memory, @omit = model, memory, omit
        end

        def start(job)
          @job = job
          @blocks, @open = [], nil
          # Blank text waits for more: a block of nothing else is an error to
          # these clients when it comes back to them in the history.
          @blank = +''
          @started = false
          @prompt = {total: job.ids.size, cache: 0}
        end

        # Prefill begins: from here on it is known what the cache serves.
        def progress(info)
          return keepalive unless (fields = info[:prompt_progress])
          return if @started
          @prompt = fields
          open_message
        end

        def event(kind, value, _timings = nil)
          case kind
          when :reasoning_content then add('thinking', value) unless value.empty?
          when :content
            return add('text', value) if @open == 'text'
            @blank << value
            return if @blank.strip.empty?
            value, @blank = @blank.lstrip, +''
            add('text', value)
          when :tool_calls then value.each { |call| tool_use(call) }
          end
        end

        def keepalive(_note = nil) = send_named(type: 'ping')

        def finish(reason, usage, stats, reply)
          close_block
          stop = reply.stopped_by
          remember(reply) if reason != 'length' && stop.nil?
          ending = {stop_reason: stop ? 'stop_sequence' : {'length' => 'max_tokens', 'tool_calls' => 'tool_use'}.fetch(reason, 'end_turn'),
                    stop_sequence: stop}
          usage = usage(usage[:prompt_tokens], usage.dig(:prompt_tokens_details, :cached_tokens), usage[:completion_tokens])
          own = stats.slice(:citron)
          return @out.write(JSON.generate(message.merge(content: @blocks, **ending, usage: usage, **own))) unless @job.stream
          open_message
          send_named(type: 'message_delta', delta: ending, usage: usage, **own)
          send_named(type: 'message_stop')
        end

        def error(e)
          code, message = failure(e)
          type = %w[shutting_down unavailable gpu_reset].include?(code) ? 'overloaded_error' : 'api_error'
          send_named(type: 'error', error: {type: type, message: message})
        end

        private

        def message = {id: @job.id, type: 'message', role: 'assistant', model: @model}

        # input_tokens counts only what the cache did not serve.
        def usage(prompt, cached, output)
          {input_tokens: prompt-cached.to_i, cache_creation_input_tokens: 0, cache_read_input_tokens: cached.to_i, output_tokens: output}
        end

        def open_message
          return if @started
          @started = true
          send_named(type: 'message_start', message: message.merge(content: [], stop_reason: nil, stop_sequence: nil,
                                                                   usage: usage(@prompt[:total], @prompt[:cache], 0)))
        end

        # The block's part of an event, only sent in a stream.
        def send_block(type, **fields)
          return unless @job.stream
          open_message
          send_named(type: "content_block_#{type}", index: @blocks.size-1, **fields)
        end

        def add(type, text)
          open_block(type, type == 'thinking' ? {type: type, thinking: +'', signature: ''} : {type: type, text: +''}) unless @open == type
          if type == 'thinking' && @omit
            @omitted << text
          else
            @blocks.last[type.to_sym] << text
            send_block('delta', delta: {type: "#{type}_delta", type.to_sym => text})
          end
        end

        def open_block(type, block)
          close_block
          @blocks << block
          @open, @omitted = type, +''
          send_block('start', content_block: block)
        end

        def close_block
          @blank = +''
          return unless @open
          if @open == 'thinking'
            signature = @blocks.last[:signature] = @omit ? Messages.sign(@omitted) : SIGNATURE
            send_block('delta', delta: {type: 'thinking_delta', thinking: ''}) if @omit
            send_block('delta', delta: {type: 'signature_delta', signature: signature})
          end
          send_block('stop')
          @open = nil
        end

        def tool_use(call)
          name, arguments = call[:function].values_at(:name, :arguments)
          open_block('tool_use', {type: 'tool_use', id: call[:id].sub(/\Acall_/, 'toolu_'), name: name, input: {}})
          send_block('delta', delta: {type: 'input_json_delta', partial_json: arguments})
          @blocks.last[:input] = JSON.parse(arguments)
          close_block
        end

        # Read as the next request will be, so that it is the same reply.
        def remember(reply)
          return unless @memory && reply.tokens
          transcript = Transcript.new
          Server::Messages.reply(transcript, JSON.parse(JSON.generate(@blocks)))
          @memory.keep(@job.conversation.messages + transcript.messages, reply.tokens, answer: !@job.options[:thinking])
        end
      end
    end
  end
end
