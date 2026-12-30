require_relative 'histogram'

module Citron
  # Histograms and counters over the finished requests of a server, for GET
  # /metrics. The request log feeds it one record at a time, with the times
  # of the record before they were rounded (TimeAccount#account).
  #
  # Labels only take values that this code knows: never a key, a request's
  # label or anything else a client sends.
  class Metrics
    # name => [help, bounds, field of the account or record, divisor]
    HISTOGRAMS = {
      request_duration_seconds: ['Time from a request\'s arrival to the end of its reply.', Histogram::SECONDS, :duration_ms, 1000],
      time_to_first_token_seconds: ['Time from arrival to the first token, of reasoning or answer.', Histogram::SECONDS, :ttft_ms, 1000],
      time_to_first_content_seconds: ['Time from arrival to the first token of the answer or of a tool call.', Histogram::SECONDS, :ttfc_ms, 1000],
      request_queue_seconds: ['Time a request waited for a slot, without a run that lost its GPU.', Histogram::SECONDS, :waited_ms, 1000],
      request_gpu_wait_seconds: ['Time a request with a slot waited for the GPU thread to start it.', Histogram::SECONDS, :gpu_wait_ms, 1000],
      request_setup_seconds: ['Time on the GPU thread before the prompt was read, by where the cached tokens came from.', Histogram::SECONDS, :setup_ms, 1000],
      request_prefill_seconds: ['Time a request spent reading its prompt, waits for other requests included.', Histogram::SECONDS, :prefill_ms, 1000],
      request_decode_seconds: ['Time from the start of a reply to its last token, waits for other requests included.', Histogram::SECONDS, :decode_ms, 1000],
      request_prompt_tokens: ['Prompt tokens of a request.', Histogram::TOKENS, :prompt_tokens, 1],
      request_prefill_tokens: ['Prompt tokens of a request that the cache did not hold.', Histogram::TOKENS, :prefill_tokens, 1],
      request_generated_tokens: ['Tokens generated for a request.', Histogram::TOKENS, :generated_tokens, 1],
      request_decode_tokens_per_second: ['Decode speed of a request, waits for other requests included.', Histogram::RATES, :decode_per_second, 1],
      tokenize_seconds: ['Time to turn a prompt into tokens.', Histogram::SECONDS, :tokenize_ms, 1000]
    }.freeze
    STALLS = ['Gaps of 250 ms or more in a reply while other requests had the GPU, by what those did.', Histogram::SECONDS.drop_while { |s| s < 0.5 }].freeze
    # The terms that add up to a request's time.
    PHASES = %i[parse queue lost move gpu_wait setup prefill_own prefill_blocked decode_own decode_blocked tail].freeze
    FINISHED = [%w[ok stop], %w[ok length], %w[ok tool_calls], %w[cancelled none], %w[error none], %w[refused none], %w[reset none],
                %w[shutdown none]].freeze

    # Lines of the text exposition. samples: [[suffix, labels, value], ...].
    def self.text(name, type, help, samples)
      out = +"# HELP citron_#{name} #{help}\n# TYPE citron_#{name} #{type}\n"
      samples.each do |suffix, labels, value|
        out << "citron_#{name}#{suffix}"
        out << "{#{labels.map { |k, v| %(#{k}="#{v.to_s.gsub(/[\\"\n]/) { |c| c == "\n" ? '\n' : "\\#{c}" }}") }.join(',')}}" unless labels.empty?
        out << " #{value}\n"
      end
      out
    end

    def initialize
      @lock = Mutex.new
      @histograms = HISTOGRAMS.to_h { |name, (_, bounds)| [name, Histogram.new(bounds, labelled: name == :request_setup_seconds)] }
      @stalls = Histogram.new(STALLS.last, labelled: true)
      @phases = PHASES.to_h { |phase| [phase, 0.0] }
      @finished = FINISHED.to_h { |pair| [pair, 0] }
    end

    # A request that ran, or waited to. Only whole replies count in the
    # histograms: one that was cut short says nothing about speed.
    # record: as logged. account: TimeAccount#account. stalls: all of them,
    # as the account has only the longest.
    def request(record, account, stalls = [])
      values = {**record, **account, waited_ms: account[:queue_ms] - account[:lost_ms].to_f}
      phases = Metrics.phases(account)
      ended = [record[:status], record[:finish_reason] || 'none']
      @lock.synchronize do
        @finished[ended] = @finished.fetch(ended, 0) + 1
        phases.each { |phase, ms| @phases[phase] += ms }
        next unless record[:status] == 'ok'
        HISTOGRAMS.each do |name, (_, _, field, divisor)|
          # Without a second token there is no decoding to measure.
          next if values[field].nil? || (name == :request_decode_tokens_per_second && !values[field].positive?)
          @histograms[name].add(values[field].fdiv(divisor), name == :request_setup_seconds ? {path: values[:setup_path] || 'none'} : {})
        end
        stalls.each { |_, ms, cause| @stalls.add(ms/1000, {cause: cause}) }
      end
    end

    # A request that was turned away before it had a place in line.
    def refused = @lock.synchronize { @finished[%w[refused none]] += 1 }

    # An account's milliseconds by PHASES.
    def self.phases(account)
      lost = account[:lost_ms].to_f
      read, decoded = account.values_at(:prefill_own_ms, :decode_own_ms)
      {parse: account[:parse_ms], queue: account[:queue_ms]-lost, lost: lost, move: account[:move_ms], gpu_wait: account[:gpu_wait_ms],
       setup: account[:setup_ms], prefill_own: read || account[:prefill_ms], prefill_blocked: read ? account[:prefill_ms]-read : 0.0,
       decode_own: decoded || account[:decode_ms], decode_blocked: decoded ? account[:decode_ms]-decoded : 0.0, tail: account[:tail_ms]}
    end

    def prometheus
      @lock.synchronize do
        out = Metrics.text(:requests_total, 'counter', 'Completion requests that ended, by how, and why the reply did.',
                           @finished.map { |(status, reason), n| [nil, {status: status, finish_reason: reason}, n] })
        out << Metrics.text(:request_phase_seconds_total, 'counter', 'Time of all requests by what it went to. Requests overlap: this is not GPU time.',
                            @phases.map { |phase, ms| [nil, {phase: phase}, (ms/1000).round(3)] })
        HISTOGRAMS.each { |name, (help, *)| out << Metrics.text(name, 'histogram', help, @histograms[name].samples) }
        out << Metrics.text(:decode_stall_seconds, 'histogram', STALLS.first, @stalls.samples)
      end
    end
  end
end
