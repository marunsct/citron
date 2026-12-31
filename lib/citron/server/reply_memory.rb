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

      # message: the reply as Transcript makes an assistant message of what
      # the client got.
      def keep(message, ids, answer:)
        # Where the prompt has that token, the server expects an image.
        return if ids.include?(Images::TOKEN)
        id = fingerprint(message) or return
        kept = Kept.new(ids.pack('l<*'), answer).freeze
        @lock.synchronize do
          forget(id)
          @kept[id] = kept
          @bytes += kept.packed.bytesize
          forget(@kept.first[0]) while @kept.size > @most || @bytes > @most_bytes
        end
      end

      # The reply that message sends back, or nil.
      def find(message)
        id = fingerprint(message) or return
        # Used last, so that those of a conversation that goes on stay: one
        # that went missing would change its prompt from there on.
        @lock.synchronize { @kept[id] = @kept.delete(id) if @kept.key?(id) }
      end

      def size = @lock.synchronize { @kept.size }

      private

      def forget(id)
        old = @kept.delete(id)
        @bytes -= old.packed.bytesize if old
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
