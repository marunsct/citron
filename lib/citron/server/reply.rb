module Citron
  class Server
    # What one reply turned out to be: for the counters, the request log and,
    # where its output was guided, the client.
    class Reply
      # Tool calls by what became of them, each counted once:
      #   parsed          as the model wrote them
      #   recovered       a tag was missing, but the call was clear
      #   schema_invalid  parsed, but not what the tool declares: an unknown
      #                   name, a required parameter missing, a value of
      #                   another type
      #   unparsed        not a call; it stayed text
      CALLS = %w[parsed recovered schema_invalid unparsed].freeze
      KINDS = %w[content tool_call empty reasoning_only].freeze

      attr_reader :calls, :guided, :kind, :finish
      # The reasoning token at which it was found to repeat itself.
      attr_accessor :thinking_loop_at
      # The stop string that ended it, if one did.
      attr_accessor :stopped_by
      # true if --max-request-seconds ended it.
      attr_accessor :deadline
      # Every token generated, where somebody set this to a list for them.
      attr_accessor :tokens

      def initialize = @calls = Hash.new(0)

      # called: whether a tool call was passed on. content: whether any text
      # was. thinking: whether the reply ended inside its thinking block.
      def finished(finish, called:, content:, thinking:)
        @finish = finish
        @kind = if called then 'tool_call'
                elsif content then 'content'
                elsif thinking then 'reasoning_only'
                else 'empty'
                end
      end

      # report: Guided::Report.
      def guided_by(report, kind, valid)
        @guided = {kind: kind, result: report.failed ? 'failed' : valid ? 'valid' : 'invalid', forced: report.forced, fallbacks: report.fallbacks,
                   relaxed: report.relaxed?}
      end

      # The guided part of the response.
      def guided_to_h = @guided && {valid: @guided[:result] == 'valid', **@guided.slice(:forced, :fallbacks)}

      # Fields of the request's log record; nil ones are left out.
      def log_fields
        {empty_reply: @kind == 'empty' || @kind == 'reasoning_only' || nil, ended_in_reasoning: @kind == 'reasoning_only' || nil,
         thinking_loop_at: @thinking_loop_at, tool_calls: (@calls.dup unless @calls.empty?), guided: @guided&.fetch(:result),
         deadline: @deadline}
      end
    end

    # Totals over all replies, for /metrics.
    class ReplyStats
      HELP = {
        replies_total: 'Finished replies by what they held: content, a tool call, nothing, or only reasoning.',
        tool_calls_total: 'Tool calls the model wrote, by whether they parsed, were recovered, broke their schema or stayed text.',
        thinking_loops_total: 'Replies whose reasoning repeated itself.',
        deadline_ends_total: 'Replies that --max-request-seconds ended.',
        guided_total: 'Guided replies by format and by whether they kept it.',
        guided_forced_total: 'Tokens of guided replies that were certain and written without a candidate of the model.',
        guided_fallback_total: 'Places where no candidate of a guided reply fitted, by what was done.',
        draft_proposals_total: 'Drafted tokens judged by the target, by the drafter\'s confidence (eighths), place in the block, phase and outcome.',
        draft_copy_tokens_total: 'Tokens drafted by copying from the conversation, by outcome.'
      }.freeze

      def initialize
        @lock = Mutex.new
        @counts = HELP.keys.to_h { |name| [name, Hash.new(0)] }
        # Zeros from the start, so that a rate has something to rise from.
        Reply::KINDS.each { |kind| %w[stop length].each { |finish| @counts[:replies_total][{kind: kind, finish: finish}] = 0 } unless kind == 'tool_call' }
        @counts[:replies_total][{kind: 'tool_call', finish: 'tool_calls'}] = 0
        Reply::CALLS.each { |result| @counts[:tool_calls_total][{result: result}] = 0 }
        %i[thinking_loops_total deadline_ends_total guided_forced_total].each { |name| @counts[name][{}] = 0 }
      end

      def add(reply, tally = nil)
        @lock.synchronize do
          count(:replies_total, kind: reply.kind, finish: reply.finish) if reply.kind
          reply.calls.each { |result, n| count(:tool_calls_total, n, result: result) }
          count(:thinking_loops_total) if reply.thinking_loop_at
          count(:deadline_ends_total) if reply.deadline
          if (guided = reply.guided)
            count(:guided_total, kind: guided[:kind], result: guided[:result])
            count(:guided_forced_total, guided[:forced])
            count(:guided_fallback_total, reason: 'relaxed') if guided[:relaxed]
            count(:guided_fallback_total, reason: 'failed') if guided[:result] == 'failed'
          end
          tally&.counts&.each { |(bin, pos, phase, outcome), n| count(:draft_proposals_total, n, bin: bin, pos: pos, phase: phase, outcome: outcome) }
          if tally&.copied&.positive?
            count(:draft_copy_tokens_total, tally.copies_accepted, outcome: 'accepted')
            count(:draft_copy_tokens_total, tally.copied-tally.copies_accepted, outcome: 'rejected')
          end
        end
      end

      def prometheus
        @lock.synchronize do
          @counts.map do |name, samples|
            lines = samples.map do |labels, n|
              "citron_#{name}#{"{#{labels.map { |k, v| %(#{k}="#{v}") }.join(',')}}" unless labels.empty?} #{n}\n"
            end
            "# HELP citron_#{name} #{HELP[name]}\n# TYPE citron_#{name} counter\n#{lines.join}"
          end.join
        end
      end

      private

      def count(name, n = 1, **labels) = @counts[name][labels] += n
    end
  end
end
