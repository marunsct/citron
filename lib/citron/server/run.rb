module Citron
  class Server
    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    # Generating one reply: sampled tokens become reasoning, text and tool calls.
    module Run
      private

      def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, pause = nil, cache: @cache, header: nil, loops: 1, cache_options: {})
        field = thinking ? :reasoning_content : :content
        emit = proc { |s| yield field,s }
        # Stop strings end the answer, not the reasoning before it.
        output = Output.new(thinking ? [] : stops, &emit)
        call_bytes = nil
        # Calls made inside the reasoning, with their text (no call: a broken
        # one after them). They count if the reply ends on them, </think> or
        # not; anything else after one makes it a draft.
        held = []
        # The whitespace after a </think> that left calls held.
        closed = nil
        release = lambda do |rest = ''.b|
          text = held.map(&:last).join.b + rest
          held.clear
          throw :stop, 'stop' unless text.empty? || output.write(text)
        end
        calls = 0
        reasoning_tokens = 0
        reason = catch(:stop) do
          answer = lambda do
            release.call
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          end
          cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings,
                          pause: pause, quantum: @quantum, header: header, **(loops > 1 ? {loops: loops} : {}), **cache_options) do |id|
            timings.record_token
            reasoning_tokens += 1 if thinking && !closed
            if closed
              piece = Vocab.piece(@vocab,id).b
              if id != @tool_start && piece.strip.empty?
                closed << piece
                next
              end
              # The reply goes on: the held calls were drafts.
              answer.call
              throw :stop, 'stop' unless closed.empty? || output.write(closed)
              closed = nil
            end
            if thinking
              if call_bytes && id == @tool_end
                body = call_bytes.force_encoding('UTF-8').scrub
                call_bytes = nil
                if (call = conversation.parse_call(body))
                  held << [call, "<tool_call>#{body}</tool_call>".b]
                elsif held.empty?
                  release.call("<tool_call>#{body}</tool_call>".b)
                else
                  held << [nil, "<tool_call>#{body}</tool_call>".b]
                end
                next
              elsif call_bytes && id != @end_thinking
                call_bytes << Vocab.piece(@vocab,id)
                # A mention of the tag, not a call: back into the reasoning.
                start = call_bytes.lstrip
                if start.bytesize >= 10 && !start.start_with?('<function=')
                  release.call('<tool_call>'.b + call_bytes)
                  call_bytes = nil
                end
                next
              elsif id == @tool_start && conversation&.callable?
                call_bytes = +''.b
                next
              elsif !held.empty? && id != @end_thinking && (piece = Vocab.piece(@vocab,id)).b.strip.empty?
                held.last[1] << piece.b
                next
              end
              if id == @end_thinking && !call_bytes && !held.empty?
                closed = ''.b
                next
              end
              release.call(call_bytes ? '<tool_call>'.b + call_bytes : ''.b)
              call_bytes = nil
              if id == @end_thinking
                answer.call
              else
                throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
              end
            elsif call_bytes && id == @tool_end
              body = call_bytes.force_encoding('UTF-8').scrub
              if (call = conversation.parse_call(body))
                yield :tool_calls, [call.merge(index: calls)]
                calls += 1
              else
                throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
              end
              call_bytes = nil
            elsif call_bytes
              call_bytes << Vocab.piece(@vocab,id)
            elsif id == @tool_start && conversation&.callable?
              output.finish
              output = Output.new(stops, &emit)
              call_bytes = +''.b
            else
              throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
            end
          end
          # The reply ended on the calls its reasoning made.
          if thinking && !held.empty? && timings.predicted_n < limit
            held.each do |call,text|
              next output.write(text) unless call
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            end
            held.clear
            output.write('<tool_call>'.b + call_bytes) if call_bytes
            call_bytes = nil
          end
          release.call unless held.empty?
          throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
          output.finish
          if timings.predicted_n == limit
            'length'
          elsif calls.positive?
            'tool_calls'
          else
            'stop'
          end
        end
        usage = {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: timings.cache_n},
                 completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}
        usage[:completion_tokens_details] = {reasoning_tokens: reasoning_tokens} if reasoning_tokens.positive?
        [reason, usage]
      end
    end
  end
end
