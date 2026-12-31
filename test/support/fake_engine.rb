require_relative '../../lib/citron/prompt_cache'

# A stand-in for PromptCache: everything Replica and Server ask of an engine,
# without a GPU or a model. Each request gets the reply its script says.
class FakeEngine
  Cancelled = Citron::PromptCache::Cancelled
  Request = Struct.new(:ids, :limit, :sampling, :seed, :reuse, :key, :header, :loops, :parts, :pin, :reply, keyword_init: true)

  attr_reader :index, :gpu, :capacity, :slots, :requests, :moved, :stats
  # reply: the tokens of a request's reply, or a callable that gives them for
  # a Request. cached: how many prompt tokens the cache serves, or a callable.
  attr_accessor :reply, :cached
  # Seconds a chunk of prefill (of prefill_chunk tokens) and a token take.
  attr_accessor :prefill_delay, :prefill_chunk, :token_delay
  # Resident conversations, as the router reads them.
  attr_accessor :residents
  # An error that loading the model or recording its graphs raises.
  attr_accessor :fail_load, :fail_prepare

  def initialize(index = 0, gpu = nil, capacity = 4096, slots = 1, reply: [])
    @index, @gpu, @capacity, @slots, @reply = index, gpu, capacity, slots, reply
    @cached, @prefill_delay, @prefill_chunk, @token_delay = 0, 0, 2048, 0
    @requests, @moved, @residents, @failures = [], [], [], {}
    @stats = {started: 0, finished: 0, cancelled: 0, failed: 0, tokens: 0}
    @open = true
  end

  # Raise error on the nth request from now (1 is the next), after it gave
  # that many tokens.
  def fail(error, on: 1, after: 0) = @failures[@stats[:started] + on] = [error, after]

  # While held, requests stop before their first token, as during a long
  # prefill; they can still be cancelled.
  def hold = @open = false
  def release = @open = true

  def configuration(_sampling, _ids) = :shared
  def prepare(_sampling, _ids) = @fail_prepare && raise(@fail_prepare)
  def load = @fail_load && raise(@fail_load)
  def closed? = !!@closed
  def close = @closed = true
  def unloads = @unloads.to_i
  # What it held waits in the store, as far as anyone can tell.
  def unload
    @unloads = unloads + 1
    kept = @residents.count { |resident| resident.size.positive? }
    @residents = []
    [kept, 0]
  end
  def sync_step = false
  def persist_residents(_disk, _deadline) = 0

  def move_out(slot, key, size)
    @moved << [slot, key, size]
    true
  end

  # pause is called where PromptCache would: between chunks of prefill and
  # every quantum tokens.
  def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, pause: nil, quantum: 32, header: nil, loops: 1, parts: nil, pin: nil)
    number = @stats[:started] += 1
    request = Request.new(ids: ids, limit: limit, sampling: sampling, seed: seed, reuse: reuse, key: key, header: header, loops: loops, parts: parts, pin: pin)
    request.reply = @reply.respond_to?(:call) ? @reply.call(request) : @reply
    @requests << request
    error, after = @failures.delete(number)
    timings.slot = 0 if timings
    prefill(request, timings, pause)
    raise error if error && after.zero?
    request.reply.first(limit).each_with_index do |id, i|
      wait(@token_delay, pause)
      yield id
      @stats[:tokens] += 1
      raise error if error && i+1 == after
      pause&.call if ((i+1) % quantum).zero?
    end
    @stats[:finished] += 1
  rescue Cancelled
    @stats[:cancelled] += 1
    raise
  rescue StandardError
    @stats[:failed] += 1
    raise
  end

  private

  def prefill(request, timings, pause)
    cached = @cached.respond_to?(:call) ? @cached.call(request) : @cached
    fresh = request.ids.size - cached - (request.limit.zero? ? 1 : 0)
    timings&.start_prompt(fresh, cached)
    (0...fresh).step(@prefill_chunk) do |from|
      wait(@prefill_delay, pause)
      timings&.advance_prompt([@prefill_chunk, fresh-from].min)
      pause&.call if from+@prefill_chunk < fresh
    end
    wait(0.002, pause) until @open
    timings&.finish_prompt
  end

  # Sleep, letting other requests run meanwhile.
  def wait(seconds, pause)
    return unless seconds.positive?
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + seconds
    loop do
      pause&.call
      left = deadline - Process.clock_gettime(Process::CLOCK_MONOTONIC)
      return if left <= 0
      sleep [left, 0.002].min
    end
  end
end
