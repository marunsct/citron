require_relative 'sim_target'
require_relative '../../lib/citron/replica'
require_relative '../../lib/citron/router'
require_relative '../../lib/citron/slot_scheduler'
require_relative '../../lib/citron/scheduler'
require_relative '../../lib/citron/timings'

# Runs the engine's own Scheduler, Router, SlotScheduler, PromptCache and
# SessionStore on simulated GPUs (sim_target.rb), in virtual time, with every
# GPU thread and client a fiber of one thread: the same input gives the same
# output, and hours of traffic take minutes.

# A fiber scheduler whose clock jumps to the next thing that happens. Sleeps,
# condition variables and queues inside #run keep virtual time, and
# Process.clock_gettime reads it. Only Queue#pop's timeout does not: Ruby
# compares it with the real clock, so such a pop just waits on.
class VirtualClock
  Wait = Struct.new(:fiber, :woken)
  UNITS = {nil => 1.0, float_second: 1.0, float_millisecond: 1e3, float_microsecond: 1e6, second: 1, millisecond: 1000, microsecond: 1_000_000,
           nanosecond: 1_000_000_000}.freeze

  module Reading
    def clock_gettime(id, unit = nil)
      scheduler = Fiber.scheduler if id == Process::CLOCK_MONOTONIC
      return super unless scheduler.is_a?(VirtualClock)
      time = scheduler.now*UNITS.fetch(unit)
      unit.nil? || unit.start_with?('float') ? time : time.to_i
    end
  end
  Process.singleton_class.prepend(Reading)

  # Seconds since the start.
  attr_reader :now

  # Run the block, and the fibers it starts with Fiber.schedule, on a thread
  # of their own until no fiber can go on, one calls #finish or, when given,
  # the clock would pass finish seconds. Fibers that still wait are dropped.
  # Returns the clock.
  def self.run(finish: Float::INFINITY, &block)
    Thread.new do
      Thread.current.report_on_exception = false
      clock = new
      Fiber.set_scheduler(clock)
      Fiber.schedule { block.call(clock) }
      clock.send(:turn_until, finish)
      clock
    ensure
      Fiber.set_scheduler(nil)
    end.value
  end

  def initialize
    @now = 0.0
    @ready = []
    @waits = {}.compare_by_identity
    @timers = []
    @order = 0
  end

  # Stop at the next moment, whatever else is planned.
  def finish = @finished = true

  # --- the hooks Ruby calls
  def fiber(&block)
    Fiber.new(blocking: false) do
      block.call
    rescue StandardError => e
      @error ||= e
    end.tap { |fiber| @ready << fiber }
  end

  def block(_blocker, timeout = nil)
    wait = @waits[Fiber.current] = Wait.new(Fiber.current, false)
    push(@now+timeout, wait) if timeout
    @loop.transfer
    wait.woken
  end

  def unblock(_blocker, fiber)
    wait = @waits.delete(fiber) or return
    wait.woken = true
    @ready << fiber
  end

  def kernel_sleep(duration = nil) = block(:sleep, duration)
  # Log lines go out at once.
  def io_wait(_io, events, _timeout) = events
  def close; end

  private

  def turn_until(finish)
    @loop = Fiber.current
    loop do
      while (fiber = @ready.shift)
        fiber.transfer
        raise @error if @error
        return if @finished
      end
      time, _, wait = pop
      break @now = [finish, @now].max if time && time > finish
      break unless time
      # Woken before its time was up.
      next unless @waits[wait.fiber].equal?(wait)
      @now = time
      @waits.delete(wait.fiber)
      @ready << wait.fiber
    end
  end

  # A binary heap of [time, order, wait].
  def push(time, wait)
    heap = @timers
    i = heap.size
    order = @order += 1
    while i.positive?
      parent = heap[up = (i-1)/2]
      break if parent[0] <= time
      heap[i] = parent
      i = up
    end
    heap[i] = [time, order, wait]
  end

  def pop
    heap = @timers
    top = heap.first or return
    last = heap.pop
    return top if heap.empty?
    i = 0
    while (child = 2*i+1) < heap.size
      right = heap[child+1]
      child += 1 if right && before?(right, heap[child])
      break unless before?(heap[child], last)
      heap[i] = heap[child]
      i = child
    end
    heap[i] = last
    top
  end

  # Timers for the same moment go off in the order they were set.
  def before?(a, b) = a[0] < b[0] || (a[0] == b[0] && a[1] < b[1])
end

# The part of the server between a parsed request and its reply, on simulated
# GPUs. Build and use it inside VirtualClock.run, within SimServer.engine.
class SimServer
  # The request's fate in the fields of the server's request log.
  Reply = Struct.new(:tokens, :record)

  # accounts: Timings#account of each record.
  attr_reader :replicas, :scheduler, :store, :targets, :records, :accounts

  # Greedy sampling without sorting the candidates first: the same choice, in
  # a quarter less of a simulation's time.
  class Greedy < Citron::Sampling
    def initialize = super(temperature: 0)
    def proposal(ids, logits) = {ids[logits.index(logits.max)] => 1.0}
  end

  # shape: [[slots, tokens per slot], ...], one pair per GPU. The other
  # defaults are those of a server with two GPUs, a drafter, batch speculation
  # and a stable prefill grid. reserve: tokens of reply that a request needs
  # room for, as far as any slot has them. The rest is for the scheduler, the
  # slot schedulers and the prompt caches, by the names they have there.
  def initialize(shape, costs: SimCosts.new, draft: true, batch_speculate: true, stable: 2048, pins: 8, sync: true, cache_mib: 40_960,
                 sessions: 16, protect: true, queue_depth: 8, quantum: 32, reserve: Citron::Router::REPLY_ROOM, seed: 0,
                 age_limit: 30, reserve_slots: 0, prefill_turn: nil, hold: 0)
    @shape, @quantum, @queue_depth, @reserve = shape, quantum, queue_depth, reserve
    # No request is refused here: #crowded counts those a server would refuse.
    @scheduler = Citron::Scheduler.new(slots: shape.map(&:first), depth: 1_000_000, age_limit: age_limit, reserve: reserve_slots)
    # Not this machine's free memory: the budget alone.
    @store = Citron::SessionStore.new(ram_mib: cache_mib, meminfo: '')
    @targets = shape.each_with_index.map { |(slots, capacity), gpu| SimTarget.new(slots, capacity, costs, gpu: gpu) }
    @replicas = shape.each_with_index.map do |(slots, capacity), gpu|
      cache = Citron::PromptCache.new(@targets[gpu], nil, capacity, draft: (seed if draft), gpu_index: gpu, sessions: sessions*shape.size, store: @store,
                                      slots: slots, sync: sync, batch_speculate: draft && batch_speculate, pins: pins, stable: stable || nil, protect: protect,
                                      prefill_turn: prefill_turn, hold: hold)
      idle = -> { cache.sync_step } if sync
      Citron::Replica.new(gpu, cache, SimServer.fibers { Citron::SlotScheduler.new(slots, quantum: quantum, name: "sim#{gpu}", idle: idle) }, gpu_index: gpu, capacity: capacity)
    end
    @router = Citron::Router.new(@replicas)
    @records, @accounts, @stalls = [], [], []
    @since, @time = now, Array.new(shape.size) { Hash.new(0.0) }
    @decoding = Array.new(shape.size, 0)
    @changed = Array.new(shape.size, now)
    @crowded = @too_long = 0
    @base = totals
  end

  # Stand-ins for what opens a model, for the length of the block.
  def self.engine(&)
    swap([Citron::Qwen4Verifier, :open, ->(target, *, **, &ready) { ready.call(target) }],
         [Citron::Qwen4, :prefill_batch, ->(*, **) { SimCosts::WIDTHS.first }],
         [Citron::DraftGraph, :new, ->(seed, *, **) { SimDrafter.graph(seed: seed) }],
         # Requests end at their limit.
         [Citron::Vocab, :eog?, ->(_, _) { false }], &)
  end

  # Threads made in the block are fibers of this one.
  Fibers = Struct.new(:name)
  def self.fibers(&) = swap([Thread, :new, ->(*, &body) { Fibers.new.tap { Fiber.schedule(&body) } }], &)

  def self.swap(*methods)
    kept = methods.map { |object, name, _| [object, name, object.method(name)] }
    methods.each { |object, name, body| object.define_singleton_method(name, body) }
    yield
  ensure
    kept.each { |object, name, method| object.define_singleton_method(name, method) }
  end
  private_class_method :swap

  # One request, from the calling fiber, as Server's Completion runs it. limit
  # is how many tokens the reply has. nil if no slot could hold the prompt,
  # which a server answers with context_length_exceeded. ends: tokens after
  # which the client's side ends the reply, as at a stop string or a deadline.
  # from: whose waits #summary tells apart, by default those of each priority.
  def request(ids, limit, key: nil, priority: 'normal', ends: nil, from: priority)
    if ids.size >= @shape.map(&:last).max
      @too_long += 1
      return
    end
    queued = @scheduler.queued
    arrived = now
    need = [ids.size+@reserve, @shape.map(&:last).max].min
    routing = Citron::Router::Request.new(key, @replicas.size > 1 ? Citron::PromptCache.chain(ids) : nil, true, 1, ids.size, need)
    ticket = @scheduler.enqueue(passable: @router.picky?(routing), priority: priority)
    # Those of high priority only see the others of theirs ahead.
    @crowded += 1 if (ticket.high? ? @scheduler.position(ticket) : queued) >= @queue_depth
    plan = nil
    choose = lambda do |free|
      plan = @router.plan(free, routing) or next
      @router.claim_home(plan)
      plan.replica
    end
    timings = Citron::Timings.new
    timings.arrived(arrived*1000)
    timings.enqueued(ticket.enqueued_at)
    ticket.run(choose: choose) do |group|
      timings.granted(ticket.wait_ms)
      timings.moving { @replicas[plan.move_from].release(plan.slot, plan.key, plan.size) } if plan.move_from
      replica = @replicas[group]
      # From its first report on, the replica knows the slot as busy.
      timings.on_progress = ->(_) { @router.release_home(plan) }
      limit = [limit, @shape[group].last - ids.size].min
      tokens = []
      first = nil
      work = lambda do |pause, _out|
        replica.cache.generate(ids, limit, sampling: Greedy.new, seed: 1, reuse: true, key: key, timings: timings,
                               pause: pause, quantum: @quantum) do |id|
          first ||= now.tap { decoding(group, 1) }
          timings.record_token
          break if tokens.size == ends
          tokens << id
        end
      ensure
        decoding(group, -1) if first
      end
      replica.run(nil, ids, work, meter: timings)
      t = timings.to_h
      @accounts << timings.account
      @stalls.concat(timings.stalls.map { |_, ms, _| ms })
      @records << {t: now, key: key, gpu: group, prompt_tokens: ids.size, cached_tokens: t[:cache_n], prefill_tokens: t[:prompt_n],
                   generated_tokens: tokens.size, queue_ms: ticket.wait_ms, first_token_ms: (first-arrived)*1000, duration_ms: (now-arrived)*1000,
                   cache_path: t[:cache_path], cache_reason: t[:cache_reason], cache_diverged_at: t[:cache_diverged_at],
                   cache_cause: t[:cache_cause], cache_lost_tokens: t[:cache_lost_tokens], from: from}
      Reply.new(tokens, @records.last)
    end
  ensure
    @router.release_home(plan) if plan
  end

  # Forget what was counted so far, such as while the cache warmed up.
  def start_counting
    @replicas.each_index { |gpu| decoding(gpu, 0) }
    @since = now
    @time.each(&:clear)
    @records.clear
    @accounts.clear
    @stalls.clear
    @crowded = @too_long = 0
    @base = totals
  end

  # What a run shows, since #start_counting.
  def summary
    @replicas.each_index { |gpu| decoding(gpu, 0) }
    seconds = now-@since
    change = totals.merge(@base) { |_, a, b| a-b }
    spent = change.select { |(kind, _), _| kind == :ms }.transform_keys(&:last)
    card = seconds*1000*@replicas.size
    steps = change.select { |(kind, _), _| kind == :step }.transform_keys(&:last)
    list = ->(field) { @records.map { |r| r[field] }.sort }
    prompt, cached = %i[prompt_tokens cached_tokens].map { |f| list.(f).sum }
    decoding = (0..@shape.map(&:first).max).to_h { |n| [n, @time.sum { |t| t[n] } / (seconds*@replicas.size)] }
    {seconds: seconds, requests: @records.size, requests_an_hour: @records.size*3600/seconds,
     generated_a_second: list.(:generated_tokens).sum/seconds, mean_prompt: prompt.fdiv(@records.size), mean_generated: list.(:generated_tokens).sum.fdiv(@records.size),
     cached: cached.fdiv(prompt), prefilled: change[[:count, :prefilled]].to_i,
     decoding: decoding, mean_decoding: decoding.sum { |n, share| n*share },
     rows_a_step: steps.sum { |n, k| n*k }.fdiv(steps.values.sum),
     busy: spent.values.sum/card, phases: spent.transform_values { |ms| ms/card },
     queue_ms: quantiles(list.(:queue_ms)), first_token_ms: quantiles(list.(:first_token_ms)), duration_ms: quantiles(list.(:duration_ms)),
     stalls_a_request: @stalls.size.fdiv(@records.size), stall_ms: quantiles(@stalls.sort),
     stalled: @stalls.sum.fdiv(@accounts.sum { |account| account[:decode_ms] }),
     from: @records.group_by { |r| r[:from] }.sort.to_h do |from, records|
       [from, {requests: records.size, **%i[queue_ms first_token_ms duration_ms].to_h { |f| [f, quantiles(records.map { |r| r[f] }.sort)] }}]
     end,
     crowded: @crowded, too_long: @too_long, moves: change[[:stat, :moves]].to_i,
     evictions: change.select { |(kind, _), n| kind == :eviction && n.positive? }.transform_keys(&:last),
     lost: change.select { |(kind, _), n| kind == :lost && n.positive? }.transform_keys(&:last),
     read_twice: change.select { |(kind, _), n| kind == :duplicate && n.positive? }.transform_keys(&:last)}
  end

  def now = Process.clock_gettime(Process::CLOCK_MONOTONIC)

  private

  # Time by the number of requests in their decode phase, as a snapshot of the
  # slots sees them: also while the GPU reads another request's prompt.
  def decoding(gpu, change)
    @time[gpu][@decoding[gpu]] += now-@changed[gpu]
    @changed[gpu] = now
    @decoding[gpu] += change
  end

  def totals
    out = Hash.new(0)
    @targets.each do |target|
      target.spent.each { |kind, ms| out[[:ms, kind]] += ms }
      target.steps.each { |rows, n| out[[:step, rows]] += n }
      target.rounds.each { |(rows, _), n| out[[:step, rows]] += n }
      target.counts.each { |name, n| out[[:count, name]] += n }
    end
    stats = @store.stats.to_h
    {eviction: :evictions, lost: :lost_tokens, duplicate: :duplicate_opening_tokens}.each { |kind, field| stats[field].each { |name, n| out[[kind, name]] = n } }
    out[[:stat, :moves]] = stats[:moves]
    out
  end

  def quantiles(sorted) = {50 => 0.5, 95 => 0.95, 99 => 0.99}.transform_values { |q| sorted.empty? ? 0.0 : sorted[((sorted.size-1)*q).round] }
end

# Agent runs as a coding harness makes them. A run goes through stages; a
# stage is a conversation with a key of its own that calls tools: each turn
# sends the whole conversation back, with the last answer (without its
# reasoning) and a tool result added. Now and then a stage hands work to
# several subagents at once, which use its key, and waits for all of them.
# Each run waits for its replies, so a faster server gets more requests.
class AgentWorkload
  # Lengths are in tokens, lognormal [mean, sigma]; times are in seconds,
  # exponential. The "tuned" ones were set together so that eight runs on two
  # GPUs with four slots each come close to a measured day: 479 requests an
  # hour, 73% of the prompt cached, 2.6 requests decoding on each GPU, 23% of
  # the cards' time reading prompts and 62% in batched steps. Nobody has
  # checked them, or the spreads, against a request log. How long
  # conversations get follows from them and is the weakest point: it decides
  # what a smaller context per slot costs.
  DEFAULTS = {
    think: 26.0,              # tuned: a tool call and the harness between two requests
    reply: [4000, 1.0],       # tuned: about 3,600 after the limit
    reply_limit: 16_384,      # assumed
    reasoning: 0.55,          # measured: share of the output that is reasoning
    tool: [5000, 1.2],        # tuned: a tool result
    system: [6000, 0.4],      # assumed: instructions and tools of a kind of stage, the same in every run
    kinds: 5,                 # assumed
    brief: [6000, 0.6],       # assumed: a run's task and repository notes, the same in its stages
    task: [33_000, 0.7],      # tuned: what only this stage starts with
    turns: 5,                 # tuned: requests of a stage, geometric
    fan_out: 0.25,            # tuned: chance that a stage runs subagents
    subagents: 3..6,          # assumed
    subagent_task: [6000, 0.8], # assumed
    subagent_turns: 3,        # assumed
    subagent_priority: 'normal', # what a harness gives the subagents' requests
    compact_to: 0.35          # assumed: a conversation that no slot can hold starts again with this much of it
  }.freeze

  def initialize(server, runs, seed: 0, **options)
    unknown = options.keys - DEFAULTS.keys
    raise ArgumentError, "unknown option #{unknown.join(', ')}" unless unknown.empty?
    @server, @runs, @seed, @options = server, runs, seed, DEFAULTS.merge(options)
    common = Random.new(seed*1000 + 999)
    @systems = Array.new(@options[:kinds]) { text(common, length(common, :system)) }
  end

  def start
    @runs.times do |run|
      Fiber.schedule do
        rng = Random.new(@seed*1000 + run)
        sleep rng.rand*2*@options[:think]
        stages(rng, run)
      end
    end
  end

  private

  def stages(rng, run)
    brief = nil
    (0..).each do |n|
      # A new run takes the place of one that ended.
      brief = text(rng, length(rng, :brief)) if (n % 12).zero?
      stage(rng, "run#{run}-#{n}", brief)
    end
  end

  def stage(rng, key, brief)
    head = @systems.sample(random: rng) + brief + text(rng, length(rng, :task))
    turns = geometric(rng, @options[:turns])
    fan = rng.rand < @options[:fan_out] ? rng.rand(turns) : nil
    ids = head
    turns.times do |turn|
      sleep pause(rng)
      ids = turn(rng, key, ids)
      ids += fan_out(rng, key, brief) if turn == fan
    end
  end

  # The subagents share an opening of their own and the stage's key; each
  # sends back a short report.
  def fan_out(rng, key, brief)
    opening = @systems.sample(random: rng) + brief
    done = Thread::Queue.new
    count = rng.rand(@options[:subagents])
    count.times do
      own = Random.new(rng.rand(1 << 30))
      Fiber.schedule do
        ids = opening + text(own, length(own, :subagent_task))
        geometric(own, @options[:subagent_turns]).times do |i|
          sleep pause(own) if i.positive?
          ids = turn(own, key, ids, @options[:subagent_priority])
        end
        done << text(own, 400)
      end
    end
    Array.new(count) { done.pop }.sum([])
  end

  # One request; returns the next prompt.
  def turn(rng, key, ids, priority = 'normal')
    limit = [length(rng, :reply), @options[:reply_limit]].min
    until (reply = @server.request(ids, limit, key: key, priority: priority))
      ids = ids.first(ids.size*@options[:compact_to]/2) + text(rng, ids.size*@options[:compact_to]/2)
    end
    answer = reply.tokens.drop((reply.tokens.size*@options[:reasoning]).round)
    ids + answer + text(rng, length(rng, :tool))
  end

  def text(rng, size) = self.class.text(rng, size)
  def self.text(rng, size) = Array.new(size) { rng.rand(SimTarget::VOCABULARY) }
  def pause(rng) = -Math.log(1-rng.rand)*@options[:think]
  def geometric(rng, mean) = (Math.log(1-rng.rand)/Math.log(1-1.0/mean)).floor + 1

  def length(rng, name)
    mean, sigma = @options.fetch(name)
    normal = Math.sqrt(-2*Math.log(1-rng.rand))*Math.cos(2*Math::PI*rng.rand)
    [(mean*Math.exp(sigma*normal - sigma*sigma/2)).round, 16].max
  end
end

# Somebody who chats beside the agents: a message every minute or so, unless
# the last answer is still being written. All of it is assumed: 1,500 tokens of
# instructions, messages of about 200 and answers of about 600, and a new
# conversation after ten messages.
class ChatWorkload
  def initialize(server, priority: 'normal', every: 60.0, seed: 0)
    @server, @priority, @every, @rng = server, priority, every, Random.new(seed*1000 + 998)
  end

  def start
    Fiber.schedule do
      instructions = text(1500)
      at, ids = 0.0, nil
      (0..).each do |n|
        at += -Math.log(1-@rng.rand)*@every
        sleep [at-@server.now, 0].max
        ids = instructions if (n % 10).zero?
        ids += text(50 + @rng.rand(300))
        ids += @server.request(ids, 200 + @rng.rand(800), key: "chat#{n / 10}", priority: @priority, from: 'chat').tokens
      end
    end
  end

  private

  def text(size) = AgentWorkload.text(@rng, size)
end
