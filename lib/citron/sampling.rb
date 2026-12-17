module Citron
  class Sampling
    EFFORTS = %w[off low high xhigh].freeze
    DEFAULT_EFFORT = 'high'.freeze
    HISTORY = 64
    MAX_TOP_K = 64
    attr_reader :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty

    def self.for_prompt(text, raw_prompt: false, reasoning: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || text.start_with?('<|im_start|>')
      new(reasoning: reasoning, **options)
    end

    def initialize(reasoning: nil, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: 0.0, presence_penalty: nil, repetition_penalty: 1.0)
      raise ArgumentError, 'unknown reasoning effort' if reasoning && !EFFORTS.include?(reasoning)
      @reasoning = reasoning
      @temperature = Float(temperature || (reasoning == 'off' ? 0.7 : 1.0))
      @reasoning_temperature = Float(reasoning_temperature) unless reasoning_temperature.nil?
      @top_k = Integer(top_k || 20)
      @top_p = Float(top_p || (reasoning == 'off' ? 0.80 : 0.95))
      @min_p = min_p
      @presence_penalty = presence_penalty || (reasoning == 'off' ? 1.5 : 0.0)
      @repetition_penalty = repetition_penalty
      raise ArgumentError, 'temperature must be finite and nonnegative' unless @temperature.finite? && @temperature >= 0
      if @reasoning_temperature && !(@reasoning_temperature.finite? && @reasoning_temperature >= 0)
        raise ArgumentError, 'reasoning_temperature must be finite and nonnegative'
      end
      raise ArgumentError, "top-k must be between 1 and #{MAX_TOP_K}" unless @top_k.between?(1,MAX_TOP_K)
      raise ArgumentError, 'top-p must be greater than 0 and at most 1' unless @top_p.positive? && @top_p <= 1
      raise ArgumentError, 'min-p must be between 0 and 1' unless @min_p.between?(0,1)
      raise ArgumentError, 'presence penalty must be finite' unless @presence_penalty.finite?
      raise ArgumentError, 'repetition penalty must be finite and positive' unless @repetition_penalty.finite? && @repetition_penalty.positive?
    end

    # Formatted chat begins generation just after <think> or </think>. For raw
    # input only an explicit opening token at the end enables the override.
    def for_generation(vocab, ids)
      return self if @reasoning_temperature.nil? || @reasoning_temperature == @temperature
      return self unless ids.last == Vocab.tokens(vocab, '<think>').fetch(0)
      dup.start_thinking(self, Vocab.tokens(vocab, '</think>').fetch(0))
    end

    protected def start_thinking(answer, end_token)
      @answer, @end_token = answer, end_token
      @temperature = @reasoning_temperature
      self
    end

    def after_token(id) = id == @end_token ? @answer : self
    def greedy_throughout? = @temperature.zero? && (!@answer || @answer.temperature.zero?)

    def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0

    def self.distribution(ids, logits, temp, top_p=1.0, min_p=0.0)
      peak = logits.max
      return {ids[logits.index(peak)]=>1.0} if temp.zero?
      values = logits.map { |v| Math.exp((v-peak)/temp) }
      limit = top_p*values.sum
      count = 0.0
      probs = {}
      ids.each_with_index do |id,i|
        break if values[i] < min_p
        probs[id] = values[i]
        count += values[i]
        break if count >= limit
      end
      probs.transform_values { |v| v/count }
    end

    # A row holds (id, logit) pairs in descending logit order. A graph may
    # return more candidates than top_k; only the first top_k take part.
    def target(row)
      n = [row.bytesize/8, @top_k].min
      ids, logits = row.unpack('L<e'*n).each_slice(2).to_a.transpose
      Sampling.distribution(ids,logits,@temperature,@top_p,@min_p)
    end

    # The penalties of the target's penalty step (op 42 of qwen4_ops.glsl)
    # on a list of candidates: every id among the recent tokens.
    def penalize(ids, logits, recent)
      seen = recent.to_h { |id| [id,true] }
      ids.each_with_index.map do |id,i|
        v = logits[i]
        next v unless seen[id]
        (v < 0 ? v*@repetition_penalty : v/@repetition_penalty) - @presence_penalty
      end
    end

    # The drafter's proposal distribution over its candidates (in any
    # order): this request's temperature, top-k, top-p and min-p.
    def proposal(ids, logits)
      order = logits.each_index.sort_by { |i| [-logits[i],i] }.first(@top_k)
      Sampling.distribution(order.map { |i| ids[i] },order.map { |i| logits[i] },@temperature,@top_p,@min_p)
    end

    def self.draw(dist,rng)
      r = rng.rand*dist.values.sum
      dist.each { |id,w| return id if (r-=w)<0 }
      dist.keys.last
    end

    def sample(row,rng)
      Sampling.draw(target(row),rng)
    end

    def format_prompt(text)
      return text unless @reasoning
      header = "<|im_start|>system\nReasoning effort is set to #{@reasoning}."
      if text.start_with?('<|im_start|>')
        # Keep user/system turns and any tool descriptions in the effort header.
        previous = /\A<\|im_start\|>system\nReasoning effort is set to (?:off|low|high|xhigh)\.(?=\n\n|<\|im_end\|>)/
        text = text.match?(previous) ? text.sub(previous, header) : header + "<|im_end|>\n" + text
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = header + "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text + "<|im_start|>assistant\n<think>" + (@reasoning == 'off' ? '</think>' : '')
    end
  end
end
