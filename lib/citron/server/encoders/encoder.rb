require_relative '../../errors'
require_relative '../../prompt_cache'
require_relative '../../router'
require_relative '../../scheduler'

module Citron
  class Server
    module Encoders
      # What every encoder shares; chat_completions.rb describes them.
      class Encoder
        # Seconds of silence after which a stream gets a keep-alive, unless
        # --sse-keepalive says otherwise. 0 for never.
        KEEPALIVE = 0

        # What replies are written to, and when that last happened.
        class Outlet
          def initialize(out)
            @out = out
            @at = now
          end

          def write(text)
            @out.write(text)
            @at = now
          end

          def silence = now - @at
          def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        end

        def out=(out)
          @out = Outlet.new(out)
        end

        # Whether it keeps finished replies in a ReplyMemory.
        def remembers? = !!@memory

        # Send a keep-alive if the client got nothing for that many seconds.
        # Called every quarter of a second while a streamed request waits,
        # prefills or generates. Returns whether the client is still there.
        def keep_alive(seconds)
          keepalive if seconds.positive? && @out.silence >= seconds
          true
        rescue SystemCallError, IOError
          false
        end

        private

        # The code (nil for a failure of the engine) and message of an error
        # that ends a stream.
        def failure(e)
          case e
          when Scheduler::Closed then ['shutting_down', 'The server is shutting down']
          when Router::NoRoom then ['unavailable', e.message]
          when Scheduler::Unavailable then ['unavailable', 'No GPU is in service']
          when PromptCache::Stale then ['gpu_reset', 'The GPU was reset; retry the request']
          # Found only while generating, such as guided_output_failed.
          when RequestError then [e.code, e.message]
          else [nil, 'Inference failed']
          end
        end

        def send_named(event) = @out.write("event: #{event[:type]}\ndata: #{JSON.generate(event)}\n\n")
      end
    end
  end
end
