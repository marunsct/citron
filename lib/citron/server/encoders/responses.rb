require 'json'
require 'securerandom'
require_relative 'encoder'
require_relative '../transcript'

module Citron
  class Server
    module Encoders
      # POST /v1/responses. A reply is a list of items: its reasoning, its
      # messages and its calls. Clients keep the item that comes with
      # response.output_item.done and send it back in the next request.
      class Responses < Encoder
        # Codex gives up on a stream without an event for 300 seconds. A
        # comment is no event, so the keep-alive is one.
        KEEPALIVE = 15
        # What opens our reasoning in encrypted_content, the only field in
        # which Codex sends it back.
        SEAL = 'citron:'.freeze

        # Our reasoning in an encrypted_content, or nil.
        def self.unseal(content) = (content.delete_prefix(SEAL) if content.is_a?(String) && content.start_with?(SEAL))

        # names: a Server::Responses::Name for each tool, by its name in the
        # prompt.
        def initialize(model, names, memory: nil)
          @model, @names, @memory, @created = model, names, memory, Time.now.to_i
        end

        def start(job)
          @job = job
          @items, @open = [], nil
          # Blank text waits for more, or for nothing.
          @blank = +''
          @number = -1
          return unless job.stream
          send_event('created', response: response('in_progress'))
          keepalive
        end

        def progress(_info) = nil
        def keepalive(_note = nil) = send_event('in_progress', response: response('in_progress'))

        def event(kind, value, _timings = nil)
          case kind
          when :reasoning_content then add(:reasoning, value) unless value.empty?
          when :content
            return add(:message, value) if @open == :message
            @blank << value
            return if @blank.strip.empty?
            value, @blank = @blank.lstrip, +''
            add(:message, value)
          when :tool_calls then value.each { |call| tool_call(call) }
          end
        end

        def finish(reason, usage, stats, reply)
          whole = reason != 'length'
          close_item(whole)
          remember(reply) if whole && reply.stopped_by.nil?
          ending = {output: @items, usage: usage(usage), **stats.slice(:citron)}
          ending[:incomplete_details] = {reason: 'max_output_tokens'} unless whole
          final = response(whole ? 'completed' : 'incomplete', **ending)
          @job.stream ? send_event(final[:status], response: final) : @out.write(JSON.generate(final))
        end

        def error(e)
          code, message = failure(e)
          error = Server::Responses.envelope({'code' => code || 'server_error', 'message' => message})
          send_event('failed', response: response('failed', error: error))
        end

        private

        def response(status, **fields)
          {id: @job.id, object: 'response', created_at: @created, status: status, model: @model, output: [], usage: nil, error: nil,
           incomplete_details: nil, store: false, **fields}
        end

        def usage(usage)
          {input_tokens: usage[:prompt_tokens], input_tokens_details: {cached_tokens: usage.dig(:prompt_tokens_details, :cached_tokens).to_i},
           output_tokens: usage[:completion_tokens], output_tokens_details: {reasoning_tokens: usage.dig(:completion_tokens_details, :reasoning_tokens).to_i},
           total_tokens: usage[:total_tokens]}
        end

        def send_event(type, **fields)
          return unless @job.stream
          send_named(type: "response.#{type}", sequence_number: @number += 1, **fields)
        end

        # An event about the item that is open.
        def send_item(type, **fields) = send_event(type, item_id: @items.last[:id], output_index: @items.size-1, **fields)

        def open_item(kind, item)
          close_item
          @items << item
          @open, @text = kind, +''
          send_event('output_item.added', output_index: @items.size-1, item: item)
        end

        def add(kind, text)
          open_part(kind) unless @open == kind
          @text << text
          send_item(kind == :message ? 'output_text.delta' : 'reasoning_text.delta', content_index: 0, delta: text)
        end

        def open_part(kind)
          id = SecureRandom.hex(12)
          return open_item(kind, {type: 'reasoning', id: "rs_#{id}", summary: [], content: [], encrypted_content: nil}) if kind == :reasoning
          open_item(kind, {type: 'message', id: "msg_#{id}", status: 'in_progress', role: 'assistant', content: []})
          send_item('content_part.added', content_index: 0, part: part(''))
        end

        def part(text) = {type: 'output_text', text: text, annotations: []}

        def close_item(whole = true)
          @blank = +''
          return unless @open
          item = @items.last
          if @open == :message
            send_item('output_text.done', content_index: 0, text: @text)
            send_item('content_part.done', content_index: 0, part: part(@text))
            item.merge!(status: whole ? 'completed' : 'incomplete', content: [part(@text)])
          else
            send_item('reasoning_text.done', content_index: 0, text: @text)
            item.merge!(content: [{type: 'reasoning_text', text: @text}], encrypted_content: SEAL + @text)
          end
          item_done
        end

        def item_done
          send_event('output_item.done', output_index: @items.size-1, item: @items.last)
          @open = nil
        end

        def tool_call(call)
          name, arguments = call[:function].values_at(:name, :arguments)
          known = @names[name]
          item = {id: "#{known&.custom ? 'ctc' : 'fc'}_#{SecureRandom.hex(12)}", status: 'in_progress', call_id: call[:id],
                  name: known ? known.name : name, namespace: known&.namespace}.compact
          if known&.custom
            field, kind = :input, 'custom_tool_call_input'
            item = {type: 'custom_tool_call', **item}
            text = JSON.parse(arguments)[Server::Responses::INPUT].then { |input| input.is_a?(String) ? input : JSON.generate(input) }
          else
            field, kind, text = :arguments, 'function_call_arguments', arguments
            item = {type: 'function_call', **item}
          end
          open_item(:call, item.merge(field => ''))
          send_item("#{kind}.delta", delta: text)
          send_item("#{kind}.done", field => text)
          @items.last.merge!(field => text, status: 'completed')
          item_done
        end

        # Read as the next request will be, so that it is the same reply.
        def remember(reply)
          return unless @memory && reply.tokens
          transcript = Transcript.new
          JSON.parse(JSON.generate(@items)).each { |item| Server::Responses.item(transcript, item) }
          return unless transcript.messages.size == 1
          @memory.keep(@job.conversation.messages + transcript.messages, reply.tokens, answer: !@job.options[:thinking])
        end
      end
    end
  end
end
