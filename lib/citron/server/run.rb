require_relative '../thinking_loop'
require_relative 'reply'

module Citron
  class Server
    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      # The stop string that ended the text, once one has.
      attr_reader :stopped_by

      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @stopped_by = @stops.find { |s| @pending.index(s) == at }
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

      # deadline: when to stop, on the monotonic clock: the reply then ends as at
      # its limit, but not before its first token. single_call: end it after a
      # tool call.
      def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, pause = nil, cache: @cache, header: nil, loops: 1,
                         guided: nil, deadline: nil, single_call: false, cache_options: {})
        reply = timings.reply ||= Reply.new
        field = thinking ? :reasoning_content : :content
        written = false
        # The answer's text, where it has a format to keep.
        answered = +'' if guided&.schema
        emit = proc do |s|
          if field == :content && !s.empty?
            timings.answering unless written
            written = true
            answered << s if answered
          end
          yield field,s
        end
        # Stop strings end the answer, not the reasoning before it.
        output = Output.new(thinking ? [] : stops, &emit)
        call_bytes = nil
        calls = 0
        # Whether a call did not parse or, in a guided reply, does not fit.
        broken_call = false
        make = lambda do |call, result|
          timings.answering
          reply.calls[result] += 1
          broken_call ||= !conversation.fits?(call) if guided
          yield :tool_calls, [call.merge(index: calls)]
          calls += 1
        end
        spoil = lambda do |text, result|
          reply.calls[result] += 1
          broken_call = true
          warn "citron: a tool call stayed text (#{result}): #{text.byteslice(0, 200).scrub.inspect}"
        end
        recovery = @tool_call_recovery || 'safe'
        # Calls made inside the reasoning, with their text (no call: a broken
        # one after them) and what became of them. They count if the reply
        # ends on them, </think> or not; anything else after one makes it a
        # draft.
        held = []
        # The whitespace after a </think> that left calls held.
        closed = nil
        release = lambda do |rest = ''.b|
          text = held.map { |_, call_text| call_text }.join.b + rest
          held.clear
          throw :stop, 'stop' unless text.empty? || output.write(text)
        end
        # Whether the reply was cut off, by its limit or the deadline.
        cut = -> { reply.deadline || timings.predicted_n == limit }
        reasoning_tokens = 0
        recent = [] unless @thinking_loop_detect == 'off'
        reason = catch(:stop) do
          answer = lambda do
            release.call
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          end
          cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings,
                          pause: pause, quantum: loops > 1 ? @loop_quantum || @quantum : @quantum, header: header, **(loops > 1 ? {loops: loops} : {}), **cache_options) do |id|
            # Not part of the reply any more.
            break reply.deadline = true if deadline && timings.predicted_n.positive? && monotonic >= deadline
            timings.record_token
            reply.tokens&.push(id)
            if thinking && !closed
              reasoning_tokens += 1
              if recent
                recent << id
                if ThinkingLoop.due?(reasoning_tokens)
                  recent = recent.last(ThinkingLoop::WINDOW)
                  if ThinkingLoop.in?(recent)
                    reply.thinking_loop_at = reasoning_tokens
                    recent = nil
                  end
                end
              end
            end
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
                call, result = conversation.read_call(body, recovery: recovery)
                if call.nil? && held.empty?
                  release.call("<tool_call>#{body}</tool_call>".b)
                else
                  held << [call, "<tool_call>#{body}</tool_call>".b, result]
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
              call, result = conversation.read_call(body, recovery: recovery)
              if call
                make.call(call, result)
                throw :stop, 'tool_calls' if single_call
              else
                spoil.call(body, result)
                throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
              end
              call_bytes = nil
            elsif call_bytes
              call_bytes << Vocab.piece(@vocab,id)
            elsif id == @tool_start && conversation&.callable?
              output.finish
              output = Output.new(stops, &emit)
              timings.answering
              call_bytes = +''.b
            else
              throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
            end
          end
          # The reply ended inside a call, which may be whole all the same. Not
          # if it was cut off: what looks like its end may be part of a value.
          if call_bytes && cut.call
            # No mistake of the model's.
            broken_call = true unless thinking && held.empty?
          elsif call_bytes
            body = call_bytes.dup.force_encoding('UTF-8').scrub
            call, result = conversation.read_call(body, closed: false, recovery: recovery)
            if !call
              spoil.call(body, result) unless thinking && held.empty?
            elsif !thinking
              make.call(call, result)
              call_bytes = nil
            else
              held << [call, "<tool_call>#{body}".b, result]
              call_bytes = nil
            end
          end
          # The reply ended on the calls its reasoning made.
          if thinking && !held.empty? && !cut.call
            held.each do |call,text,result|
              if call
                make.call(call, result)
                single_call ? break : next
              end
              spoil.call(text, result)
              output.write(text)
            end
            held.clear
            output.write('<tool_call>'.b + call_bytes) if call_bytes
            call_bytes = nil
          end
          release.call unless held.empty?
          throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
          output.finish
          if cut.call
            'length'
          elsif calls.positive?
            'tool_calls'
          else
            'stop'
          end
        end
        reply.stopped_by = output.stopped_by
        reply.finished(reason, called: calls.positive?, content: written, thinking: thinking) unless limit.zero?
        # A prompt read ahead has no reply to check.
        if guided && !limit.zero?
          # A drafter's round may judge a token past the limit, which without
          # a drafter is never sampled: it is not part of this reply.
          guided.report.failed = nil if cut.call
          reply.guided_by(guided.report, guided.schema && calls.zero? ? 'json' : 'tool', guided.valid?(answered, calls, broken_call))
        end
        usage = {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: timings.cache_n},
                 completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}
        usage[:completion_tokens_details] = {reasoning_tokens: reasoning_tokens} if reasoning_tokens.positive?
        [reason, usage]
      end
    end
  end
end
