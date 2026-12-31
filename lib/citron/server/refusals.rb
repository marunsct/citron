require 'digest'
require 'securerandom'
require_relative '../scheduler'

module Citron
  class Server
    # What is known of a completion request before it has a place in line.
    #   id         its name in replies, the X-Request-Id header and the logs
    #   client_id  the client's own name for it, from its X-Request-Id
    #   at         when it arrived: seconds of the monotonic clock
    #   label      what the client wants to find it by (Completion#label_of)
    #   tracked    whether Completion#untrack records how it ends
    Call = Struct.new(:id, :client_id, :at, :parse_ms, :prompt_tokens, :key, :stream, :label, :tracked, keyword_init: true)

    # Requests turned away: counted, and recorded like the ones that ran, so
    # that "the server was too small" shows up somewhere.
    module Refusals
      # Reasons reported from the start; others count once they occur.
      REFUSALS = %w[queue_full loop_busy loop_unsupported loop_context_exceeded context_length_exceeded unsupported_parameter invalid_request
                    guided_schema_unsupported request_too_large model_not_found shutting_down unavailable].freeze
      REQUEUES = %w[gpu_failure gpu_reset].freeze
      # Refusals recorded in a minute, at most: clients that come back every
      # second must not push the day's requests out of the log. All count.
      REFUSALS_LOGGED = 60

      private

      # prefix: what its name starts with, as in the API it came by.
      def open_call(req, prefix)
        theirs = req['x-request-id']
        theirs = nil unless theirs.is_a?(String) && theirs.match?(/\A[\x20-\x7e]{1,128}\z/)
        Call.new(id: "#{prefix}#{%w[msg resp].include?(prefix) ? '_' : '-'}#{SecureRandom.hex(12)}", client_id: theirs, at: monotonic)
      end

      # Count a request that is answered with an error instead of running, and
      # record it, unless #untrack did.
      def refuse(call, status, code)
        return if call.nil? || call.tracked
        count_refusal(code)
        metrics.refused
        return unless log_refusal?
        request_log.add({v: RequestLog::VERSION, id: call.id, client_id: call.client_id, status: 'refused', refusal: code, http: status, stream: call.stream,
                         key: key_name(call.key), label: call.label, prompt_tokens: call.prompt_tokens,
                         parse_ms: call.parse_ms || ((monotonic - call.at) * 1000).round}.compact)
      rescue StandardError
        nil
      end

      # The refusal code of an error that sent a waiting request away.
      def refusal_of(error)
        case error
        when Scheduler::Closed then 'shutting_down'
        when Scheduler::Unavailable then 'unavailable'
        when Scheduler::Full then 'queue_full'
        end
      end

      def count_refusal(code) = count(:refusals, code)
      def count_requeue(cause) = count(:requeues, cause)

      def count(kind, name) = tally_lock.synchronize { (tallies[kind][name] ||= 0).then { |n| tallies[kind][name] = n + 1 } }
      def tally_lock = @tally_lock ||= Mutex.new
      def tallies = @tallies ||= {refusals: REFUSALS.to_h { |r| [r, 0] }, requeues: REQUEUES.to_h { |c| [c, 0] }}

      def log_refusal?
        tally_lock.synchronize do
          minute = (monotonic / 60).floor
          @refusals_logged = [minute, 0] unless @refusals_logged&.first == minute
          (@refusals_logged[1] += 1) <= REFUSALS_LOGGED
        end
      end

      # How the logs name a prompt_cache_key.
      def key_name(key) = key && Digest::SHA256.hexdigest(key)[0, 8]

      # Seconds a refused client should wait: 1, or with --retry-after what it
      # says, or an estimate from the queue. ahead: how many slots have to
      # free up first, the whole line by default.
      def retry_after(ahead = nil)
        return (@retry_after || 1).to_s unless @retry_after == :auto
        (@scheduler.estimate(ahead) || 1).ceil.clamp(1, 30).to_s
      end

      def refusal_metrics
        refusals, requeues = tally_lock.synchronize { tallies.values_at(:refusals, :requeues).map(&:dup) }
        out = +"# HELP citron_refusals_total Completion requests answered with an error instead of running, by reason (unauthorized and host_not_allowed: requests of any kind).\n# TYPE citron_refusals_total counter\n"
        refusals.each { |reason, n| out << %(citron_refusals_total{reason="#{reason}"} #{n}\n) }
        out << "# HELP citron_requests_requeued_total Requests that lost their GPU before any output and ran again, by cause.\n"
        out << "# TYPE citron_requests_requeued_total counter\n"
        requeues.each { |cause, n| out << %(citron_requests_requeued_total{cause="#{cause}"} #{n}\n) }
        out
      end
    end
  end
end
