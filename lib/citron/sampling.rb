require_relative 'errors'
require_relative 'thinking_loop'

module Citron
  class Sampling
    EFFORTS = %w[off low high xhigh].freeze
    DEFAULT_EFFORT = 'high'.freeze
    # Other clients' names for these efforts: OpenAI's none, minimal and medium.
    EFFORT_ALIASES = {'none' => 'off', 'minimal' => 'low', 'medium' => 'high'}.freeze
    HISTORY = 64
    MAX_TOP_K = 64
    attr_reader :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty
    # The effort named in the prompt's first line (#format_prompt), which
    # may differ from the effort that sets the defaults and closes the
    # thinking block (see header_effort: in #initialize).
    attr_reader :header_effort
    # Tokens that this state must produce next, first first (nil: none).
    attr_reader :forcing

    def self.for_prompt(text, raw_prompt: false, reasoning: nil, **options)
      raise RequestError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || text.start_with?('<|im_start|>')
      new(reasoning: reasoning, **options)
    end

    # header_effort: the effort the prompt's first line names, by default
    # reasoning. A request that turns thinking off for one reply keeps the
    # conversation's first line (and so its cached prefix) with
    # reasoning: 'off', header_effort: 'high': the defaults of off apply
    # and the generation prompt closes the thinking block.
    def initialize(reasoning: nil, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: 0.0, presence_penalty: nil, repetition_penalty: 1.0, header_effort: nil)
      raise RequestError, 'unknown reasoning effort' if reasoning && !EFFORTS.include?(reasoning)
      raise RequestError, 'unknown reasoning effort' if header_effort && !EFFORTS.include?(header_effort)
      raise RequestError, 'header_effort needs a reasoning effort' if header_effort && !reasoning
      @reasoning = reasoning
      @header_effort = header_effort || reasoning
      @temperature = Float(temperature || (reasoning == 'off' ? 0.7 : 1.0))
      @reasoning_temperature = Float(reasoning_temperature) unless reasoning_temperature.nil?
      @top_k = Integer(top_k || 20)
      @top_p = Float(top_p || (reasoning == 'off' ? 0.80 : 0.95))
      @min_p = min_p
      @presence_penalty = presence_penalty || (reasoning == 'off' ? 1.5 : 0.0)
      @repetition_penalty = repetition_penalty
      raise RequestError, 'temperature must be finite and nonnegative' unless @temperature.finite? && @temperature >= 0
      if @reasoning_temperature && !(@reasoning_temperature.finite? && @reasoning_temperature >= 0)
        raise RequestError, 'reasoning_temperature must be finite and nonnegative'
      end
      raise RequestError, "top-k must be between 1 and #{MAX_TOP_K}" unless @top_k.between?(1,MAX_TOP_K)
      raise RequestError, 'top-p must be greater than 0 and at most 1' unless @top_p.positive? && @top_p <= 1
      raise RequestError, 'min-p must be between 0 and 1' unless @min_p.between?(0,1)
      raise RequestError, 'presence penalty must be finite' unless @presence_penalty.finite?
      raise RequestError, 'repetition penalty must be finite and positive' unless @repetition_penalty.finite? && @repetition_penalty.positive?
    end

    # Steering for one request, as token ids (see #for_generation):
    # budget: reasoning tokens before budget_ids (a message and </think>)
    # are forced; nil for no limit. answer_ids: forced first in the answer,
    # after the thinking block (a tool call's opening). banned: never
    # sampled (<tool_call> when tools may not be called).
    # control: a Control through which budget_ids may be forced at any time.
    # guard: ids of end tokens; while thinking their probability goes to
    # </think>, so that a reply never ends without an answer, except right
    # after call_end (</tool_call>), as a call may end a reply from there.
    # watch: force budget_ids once the reasoning repeats itself (ThinkingLoop).
    # guide: a Guided::Guide that the answer, not the reasoning, is held to.
    def steer(budget: nil, budget_ids: nil, answer_ids: nil, banned: nil, control: nil, guard: nil, call_end: nil, watch: false, guide: nil)
      raise ArgumentError, 'a budget needs the tokens that end the reasoning' if (budget || control || watch) && Array(budget_ids).empty?
      banned = nil if banned&.empty?
      answer_ids = nil if answer_ids&.empty?
      guard = nil if guard&.empty?
      return self unless budget || answer_ids || banned || control || guard || watch || guide
      copy = dup
      copy.instance_variable_set(:@control, control)
      copy.instance_variable_set(:@guard, guard&.to_h { |id| [id, true] }&.freeze)
      copy.instance_variable_set(:@call_end, call_end)
      copy.instance_variable_set(:@watch, watch)
      copy.instance_variable_set(:@guide, guide)
      copy.instance_variable_set(:@budget, budget)
      copy.instance_variable_set(:@budget_ids, budget_ids&.dup&.freeze)
      copy.instance_variable_set(:@answer_ids, answer_ids&.dup&.freeze)
      copy.instance_variable_set(:@banned, banned&.to_h { |id| [id, true] }&.freeze)
      copy
    end

    # The state that samples the first generated token. Formatted chat
    # begins generation just after <think> or </think>; for raw input only
    # an explicit opening token at the end starts the thinking phase. In
    # it, reasoning_temperature applies and the budget counts; the answer
    # phase starts after </think> (or at once outside thinking) and first
    # produces answer_ids.
    def for_generation(vocab, ids)
      answer = @answer_ids ? forced(@answer_ids) : self
      phased = (@reasoning_temperature && @reasoning_temperature != @temperature) || @budget || @answer_ids ||
               @control || @guard || @watch || @guide
      return answer unless phased && ids.last == Vocab.tokens(vocab, '<think>').fetch(0)
      dup.start_thinking(answer, Vocab.tokens(vocab, '</think>').fetch(0), @reasoning_temperature)
    end

    protected def start_thinking(answer, end_token, temperature)
      @answer, @end_token = answer, end_token
      @temperature = temperature if temperature
      @left = @budget
      @forcing = @budget_ids if (@left && @left <= 0) || @control&.reasoning_ended?
      @left = nil if @forcing
      @trail = ThinkingLoop::Trail.start if @watch
      # The answer keeps the guide.
      @guide = nil
      self
    end

    # Whether the next token belongs to the reasoning, as far as that is
    # followed at all (see #for_generation).
    def reasoning? = !!@end_token

    protected def set_forcing(ids, left = nil)
      @forcing = ids.empty? ? nil : ids
      @left = left
      self
    end

    private def forced(ids) = dup.set_forcing(ids)

    protected def set_guide(guide)
      @guide = guide
      self
    end

    protected def set_reasoning(left, trail, called)
      @left, @trail, @called = left, trail, called
      self
    end

    # The state for the token after id. While tokens are forced, id is the
    # first of them; </think> ends the thinking phase however it came.
    def after_token(id)
      return @answer if @end_token && id == @end_token
      if @forcing
        rest = @forcing.drop(1)
        state = dup.set_forcing(rest.freeze)
        return @guide ? state.set_guide(@guide.after(id)) : state
      end
      return reason_on(id) if @end_token
      return self unless @guide
      guide = @guide.after(id)
      guide.equal?(@guide) ? self : dup.set_guide(guide)
    end

    # The state after a token of the reasoning.
    private def reason_on(id)
      left = @left && @left - 1
      trail = @trail&.add(id)
      return dup.set_forcing(@budget_ids) if (left && !left.positive?) || @control&.reasoning_ended? || trail&.loop?
      called = !!@guard && id == @call_end
      return self unless left || trail || called != !!@called
      dup.set_reasoning(left, trail, called)
    end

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
      return {@forcing.first => 1.0} if @forcing
      guided = @guide && !@guide.free?
      n = row.bytesize/8
      n = [n, @top_k + (@banned ? @banned.size : 0)].min unless guided
      pairs = row.unpack('L<e'*n).each_slice(2).to_a
      if @banned
        allowed = pairs.reject { |id,_| @banned[id] }
        pairs = allowed unless allowed.empty?
      end
      # What the format refuses goes first, so that top-k, top-p and min-p
      # apply to the tokens that may come.
      pairs = @guide.choose(pairs, @temperature.zero? ? 1 : @top_k) if guided
      ids, logits = pairs.first(@top_k).transpose
      close_on_end(Sampling.distribution(ids,logits,@temperature,@top_p,@min_p))
    end

    # While thinking with a guard: the probability of an end token is that of
    # </think>, after which the reply goes on to its answer. Refusing the end
    # token instead would send the model on thinking, often to its limit.
    private def close_on_end(probs)
      return probs unless @guard && @end_token && !@called && probs.any? { |id,_| @guard[id] }
      ends, rest = probs.partition { |id,_| @guard[id] }.map(&:to_h)
      rest[@end_token] = rest.fetch(@end_token,0.0) + ends.values.sum
      rest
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
    # order): this request's temperature, top-k, top-p and min-p. nil if none
    # of them fits the format that the reply is held to.
    def proposal(ids, logits)
      return {@forcing.first => 1.0} if @forcing
      order = logits.each_index.sort_by { |i| [-logits[i],i] }
      order = order.reject { |i| @banned[ids[i]] }.then { |kept| kept.empty? ? order : kept } if @banned
      if @guide && !@guide.free?
        order = @guide.legal(order.map { |i| [ids[i],i] },@temperature.zero? ? 1 : @top_k).map(&:last)
        return if order.empty?
      end
      order = order.first(@top_k)
      close_on_end(Sampling.distribution(order.map { |i| ids[i] },order.map { |i| logits[i] },@temperature,@top_p,@min_p))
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
      header = "<|im_start|>system\nReasoning effort is set to #{@header_effort}."
      if text.start_with?('<|im_start|>')
        # Keep user/system turns and any tool descriptions in the effort header.
        previous = /\A<\|im_start\|>system\nReasoning effort is set to (?:off|low|high|xhigh)\.(?=\n\n|<\|im_end\|>)/
        text = text.match?(previous) ? text.sub(previous, header) : header + "<|im_end|>\n" + text
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise RequestError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = header + "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text + "<|im_start|>assistant\n<think>" + (@reasoning == 'off' ? '</think>' : '')
    end
  end
end
