require 'digest'
require 'json'
require_relative '../images'

module Citron
  class Server
    # The tokens of recent replies, by what the client was sent, so that a
    # reply that comes back in the next request's history takes the same place
    # in the prompt, token for token, and the prompt cache holds.
    #
    # Rendering the reply again gives other tokens wherever the model did not
    # write as the chat template does: a list with spaces after its commas in a
    # tool call, a blank line before a call, text between two calls. The cache
    # would then end inside each reply that made a call.
    #
    # A reply is known by its place as well, all that was said before it. The
    # same words may have been written in other tokens elsewhere, and a
    # conversation that got those would miss the cache from there on.
    #
    # Only a cache: a reply that is not here, or that came back changed, is
    # rendered from what the client sent.
    class ReplyMemory
      REPLIES = 16_384
      BYTES = 32*1024**2

      # answer: whether the prompt had closed the thinking block already.
      Kept = Struct.new(:packed, :answer) do
        def ids = packed.unpack('l<*')
      end

      def initialize(replies: REPLIES, bytes: BYTES)
        @most, @most_bytes = replies, bytes
        @lock = Mutex.new
        @kept, @bytes = {}, 0
      end

      # messages: the conversation, and last the reply, as Transcript makes
      # an assistant message of what the client got.
      def keep(messages, ids, answer:)
        # Where the prompt has that token, the server expects an image.
        return if ids.include?(Images::TOKEN)
        id = places(messages).last or return
        kept = Kept.new(ids.pack('l<*'), answer).freeze
        @lock.synchronize do
          forget(id)
          @kept[id] = kept
          @bytes += kept.packed.bytesize
          forget(@kept.first[0]) while @kept.size > @most || @bytes > @most_bytes
        end
      end

      # For each of a conversation's messages, the reply that it sends back,
      # or nil.
      def find(messages)
        ids = places(messages)
        # Used last, so that those of a conversation that goes on stay: one
        # that went missing would change its prompt from there on.
        @lock.synchronize { ids.map { |id| @kept[id] = @kept.delete(id) if @kept.key?(id) } }
      end

      def size = @lock.synchronize { @kept.size }

      private

      def forget(id)
        old = @kept.delete(id)
        @bytes -= old.packed.bytesize if old
      end

      # What each reply among messages is known by; nil for other messages.
      def places(messages)
        before = Digest::SHA256.new
        messages.map do |message|
          reply = fingerprint(message) if message['role'] == 'assistant'
          add(before, message['role'], reply || message['content'])
          before.digest if reply
        end
      end

      # With their lengths, so that no two lists look the same.
      def add(digest, role, content)
        texts = content.is_a?(Array) ? content.flat_map { |part| [part['type'], part['text'] || part['image_url']['url']] } : [content.to_s]
        [role, texts.size.to_s, *texts].each { |text| digest << [text.bytesize].pack('Q<') << text }
      end

      # Clients trim text and write JSON their own way; neither makes it
      # another reply.
      def fingerprint(message)
        calls = Array(message['tool_calls']).map do |call|
          name, arguments = call['function'].values_at('name', 'arguments')
          [call['id'], name, plain(arguments.is_a?(String) ? JSON.parse(arguments) : arguments)]
        end
        Digest::SHA256.digest(JSON.generate([message['reasoning_content'].to_s.strip, message['content'].to_s.strip, calls]))
      rescue ArgumentError, EncodingError, JSON::JSONError
        # Half a surrogate pair, which a JSON string may hold.
        nil
      end

      def plain(value)
        case value
        when Hash then value.map { |key, v| [key, plain(v)] }.sort_by(&:first)
        when Array then [value.map { |v| plain(v) }]
        # JavaScript writes 1.0 as 1.
        when Float then value.finite? && value == value.floor && value.abs < 2**53 ? value.to_i : value
        else value
        end
      end
    end
  end
end
