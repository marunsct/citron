require 'json'
require_relative '../errors'

module Citron
  class Server
    # Puts together the messages of a Chat from the pieces that other APIs
    # send: a reply arrives there as separate blocks or items (reasoning, text,
    # each call), and a tool's result as part of the user's message.
    class Transcript
      NO_IMAGES = '[An image was here, but this server cannot read images.]'.freeze
      NOT_FETCHED = '[An image was linked here, but this server does not open links.]'.freeze

      # memory: a ReplyMemory to look replies up in. images: whether the
      # server reads them.
      def initialize(memory: nil, images: false)
        @memory, @images = memory, images
        @messages, @results = [], []
      end

      # A system or user turn. parts: a string, or what #text and #image give.
      def turn(role, parts)
        settle
        @reply = nil
        @messages << {'role' => role, 'content' => content(parts, "\n\n")}
      end

      # The next pieces belong to a new reply.
      def reply
        settle
        @messages << @reply = {'role' => 'assistant', 'content' => +''}
      end

      # Reasoning opens a reply, so after a text it begins another. After a
      # call it is a rest of the same: no reply follows a call without its
      # result, but a call that a model wrote inside its reasoning may have
      # broken text after it.
      def reasoning(text)
        reply unless @reply && (@reply['tool_calls'] || (@reply['content'].empty? && !@reply.key?('reasoning_content')))
        (@reply['reasoning_content'] ||= +'') << text
      end

      def say(text)
        reply unless @reply
        @reply['content'] << text
      end

      # arguments: an object, or its JSON. A client may send back what another
      # model wrote, which need not be an object; refusing it would end the
      # conversation for good.
      def call(id, name, arguments)
        reply unless @reply
        arguments = '{}' if arguments.nil? || arguments == ''
        parsed = arguments.is_a?(String) ? JSON.parse(arguments) : arguments
        arguments = {'arguments' => arguments} unless parsed.is_a?(Hash)
        (@reply['tool_calls'] ||= []) << {'id' => id, 'type' => 'function', 'function' => {'name' => name, 'arguments' => arguments}}
      rescue JSON::ParserError
        call(id, name, {'arguments' => arguments})
      end

      # What a tool answered to the call id.
      def result(id, parts)
        @caller ||= @reply
        @reply = nil
        @results << [id, {'role' => 'tool', 'tool_call_id' => id, 'content' => content(parts, "\n")}]
      end

      def messages
        settle
        @messages.each do |message|
          next unless @memory && message['role'] == 'assistant'
          kept = @memory.find(message)
          message[:kept] = kept if kept
        end
      end

      def text(value) = {'type' => 'text', 'text' => value.is_a?(String) ? value : ''}

      # url: a data URL, or another that the server will not open.
      def image(url)
        return text(NOT_FETCHED) unless url.is_a?(String) && url.start_with?('data:')
        return text(NO_IMAGES) unless @images
        {'type' => 'image_url', 'image_url' => {'url' => url}}
      end

      private

      # The model knows which result is whose by their order alone.
      def settle
        return if @results.empty?
        ids = Array(@caller&.dig('tool_calls')).map { |call| call['id'] }
        ordered = @results.each_with_index.sort_by { |(id, _), i| [ids.index(id) || ids.size, i] }
        @messages.concat(ordered.map { |(_, message), _| message })
        @results, @caller = [], nil
      end

      def content(parts, gap)
        return parts if parts.is_a?(String)
        # An image ends the text before it.
        runs = parts.chunk_while { |a, b| a['type'] == 'text' && b['type'] == 'text' }.map do |run|
          run.first['type'] == 'text' ? text(run.map { |part| part['text'] }.reject(&:empty?).join(gap)) : run.first
        end
        return runs.first&.fetch('text') || '' if runs.size <= 1 && runs.all? { |run| run['type'] == 'text' }
        runs
      end
    end
  end
end
