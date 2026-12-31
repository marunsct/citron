require_relative 'config'
require_relative 'generation'
require_relative 'plan'

module Citron
  # What a server with these settings will be: how many requests of what
  # length, and whether that fits the memory of its GPUs. Printed when a
  # server starts and by --print-config, and part of /props.
  class Setup
    # A GPU to serve on: its Vulkan index (nil: not known), what
    # Compute.devices says of it (nil: not there) and the bytes that the
    # plan may take now, and if nobody else used the GPU.
    Gpu = Struct.new(:index, :device, :limit, :most) do
      def to_s = index ? "GPU #{index}#{" (#{device[:name]})" if device}" : 'the GPU'
    end

    # Most slots that auto gives a GPU: a decode step takes no more requests.
    MOST_SLOTS = 8
    # MiB that auto leaves free unless --vram-reserve says how much.
    AUTO_RESERVE = 512

    # config: as given, with numbers in place of auto. plans: one for each GPU,
    # empty without one.
    attr_reader :config, :plans, :gpus

    # devices and model are looked up unless given.
    def initialize(config, devices: nil, model: nil)
      @config = config
      devices ||= list_devices
      @none = devices.none? { |device| device[:usable] }
      @gpus = choose(devices)
      @model = model
      @made = {}
      fill_in if config.auto?
      @plans = shapes.map { |shape| plan_for(shape.count, shape.size) }
      @plans = [] unless @plans.all?
    end

    # The first GPU's.
    def plan = @plans.first

    def shapes = @config.shapes
    def requests = shapes.sum(&:count)

    # The settings in one sentence.
    def sentence
      gpus, tokens = @config.gpus.size, shapes.map { |shape| number(shape.context) }
      slots = @config.even? ? "x #{count(@config.slots, 'slot')}" : "with #{shapes.map(&:count).join(' + ')} slots"
      tokens = @config.even? ? "up to #{tokens.first} tokens#{' each' if requests > 1}" : "up to #{tokens.join(' and ')} tokens each"
      text = "#{count(gpus, 'GPU')} #{slots} = #{count(requests, 'request')}, #{tokens}"
      text << "; queue #{@config['queue-depth']}; cache #{cache}"
      if @config['looped']
        text << (@config['loop-on-request'] ? "; 1 looped request per GPU, up to #{number([@config['loop-on-request'], *shapes.map(&:context)].min)} tokens" : '; every request loops')
      end
      text
    end

    # The sentence and the plan, for people.
    def report = [sentence, *@filled, plan ? tables : "No memory plan: #{@failure}"].join("\n")

    # Why the plan does not fit a GPU, and what would make it; nil if it does.
    def problem = @problem ||= describe(short_of(&:limit))
    # Whether there is a plan, and every GPU has room for it.
    def fits? = !!plan && short_of(&:limit).empty?

    # Why the server should not start: a GPU that could never hold this, or
    # none that can now. If other programs hold the memory of some GPUs, the
    # others serve, as when loading one fails.
    def refusal
      return unless @config['vram-check'] && plan
      never = short_of(&:most)
      now = short_of(&:limit)
      return describe(never) unless never.empty?
      return problem if !now.empty? && now.size == @gpus.size
      nil
    end

    # For /props: the plan of each GPU, in bytes.
    def to_a = @gpus.zip(@plans).filter_map { |gpu, plan| {gpu: gpu.index, **plan.to_h, available: gpu.limit} if plan }

    private

    def list_devices
      Compute.devices
    rescue RuntimeError => e
      warn "citron: cannot list the GPUs: #{e.message}"
      []
    end

    def choose(devices)
      reserve = @config['vram-reserve']*1024**2
      @config.gpus.map do |index|
        device = index.is_a?(Integer) ? devices.find { |d| d[:index] == index } : devices.find { |d| d[:preferred] }
        device = nil unless device&.fetch(:usable)
        next Gpu.new(index.is_a?(Integer) ? index : nil) unless device
        Gpu.new(device[:index], device, Devices.available(device)-reserve, device[:heap]-reserve)
      end
    end

    # Numbers for --slots auto (the most slots of the given context) or
    # --slot-context auto (the most tokens for the given slots). Cards of one
    # size that are to have the same get the same, or they would differ by what
    # a desktop happens to hold.
    def fill_in
      reserve = @config['vram-reserve'].zero? ? AUTO_RESERVE*1024**2 : 0
      filled = @gpus.zip(shapes).group_by { |gpu, shape| [shape.count, shape.context, shape.size, gpu.device&.fetch(:heap)] }.flat_map do |_, group|
        gpu = group.map(&:first).min_by { |g| g.limit || 0 }
        shape = group.first.last
        next group.map(&:last) unless shape.auto?
        raise Options::Error, "auto needs a GPU to size against, and #{gpu} is not there; give numbers for --slots and --slot-context" unless gpu.limit
        limit = gpu.limit-reserve
        slots, context = shape.count == :auto ? [most_slots(shape.context, limit), shape.context] : [shape.count, most_context(shape.count, limit)]
        unless slots.positive? && context.positive?
          raise Options::Error, format('auto found no %s for %s: %.2f GiB are free%s', slots.positive? ? 'context' : "slot of #{number(shape.context)} tokens that fits",
                                       gpu, [limit, 0].max/Plan::GIB, @failure ? " (#{@failure})" : '')
        end
        group.map { |g, own| own.dup.tap { |new| new.count, new.context, new.size = slots, context, slots*context } }
      end
      # In the order of the GPUs again.
      @config = @config.with_shapes(@config.gpus.map { |index| filled.find { |shape| shape.gpu == index } })
      @filled = "auto leaves #{number(reserve/1024**2)} MiB free; --vram-reserve changes that" if reserve.positive?
    end

    def most_slots(context, limit) = most(MOST_SLOTS) { |n| [n, n*context, limit] }

    # In thousands of tokens, or all that the model takes.
    def most_context(slots, limit)
      model = gguf or return 0
      longest = model.metadata.fetch('qwen4exp.context_length')
      return longest if fits_in?(slots, slots*longest, limit)
      1000*most(longest/1000) { |thousands| [slots, slots*thousands*1000, limit] }
    end

    # The largest of 1..n that fits; more never takes less memory.
    def most(n) = ((1..n).bsearch { |i| !fits_in?(*yield(i)) } || n+1) - 1

    def fits_in?(slots, size, limit) = !!plan_for(slots, size)&.total&.<=(limit)

    def gguf
      @model ||= GGUF.new(@config['model'])
    rescue StandardError => e
      @failure = e.message
      nil
    end

    # Plans take about a second each.
    def plan_for(slots, size) = @made.fetch([slots, size]) { |key| @made[key] = make_plan(slots, size) }

    # The layout code reads the model's directory, not its weights. Without
    # a plan the server still starts, and says itself what is wrong.
    def make_plan(slots, size, **changes)
      model = gguf or return
      Generation.validate_model(model, size/slots)
      Plan.for(model, **{slots: slots, context: size, draft: @config['draft'], looped: @config['looped'],
                         loop_context: loop_context(size/slots), langfix: !!@config['langfix'], batched: @config['batch-decode']}.merge(changes))
    rescue StandardError => e
      @failure = e.message
      nil
    end

    # Every GPU loops up to the same length (Boot#initialize).
    def loop_context(slot)
      asked = @config['loop-on-request'] or return
      [asked, slot, *shapes.map(&:context).grep(Integer)].min
    end

    def short_of
      @gpus.zip(@plans).select { |gpu, plan| plan && (limit = yield(gpu)) && plan.total > limit }
    end

    # The plan, or one for each shape and the GPUs that have it.
    def tables
      groups = @gpus.zip(shapes, @plans).group_by { |_, shape, _| [shape.count, shape.size] }.values
      text = groups.map do |group|
        gpus, _, plans = group.transpose
        for_whom = groups.size > 1 ? " for GPU #{gpus.map(&:index).join(' and ')}" : gpus.size > 1 ? ' for each GPU' : ''
        "Memory plan#{for_whom}, GiB\n#{table(plans.first)}"
      end.join
      return text << 'No GPU found: budget not checked' if @none
      text << @gpus.zip(@plans).map { |gpu, plan| budget(gpu, plan) }.join("\n")
    end

    def table(plan)
      labels = {weights: 'Weights', kv: "KV cache, #{plan.slots} x #{number(plan.context/plan.slots)} tokens", state: 'Recurrent states',
                scratch: 'Working memory', head: 'Output projection', drafter: 'Drafter', loop: 'Passes two and three'}
      rows = labels.filter_map { |part, label| [label, plan[part]] if plan[part].positive? } << ['Total', plan.total]
      width = rows.map { |label, _| label.size }.max
      rows.map { |label, bytes| format("  %-#{width}s  %6.2f\n", label, bytes/Plan::GIB) }.join
    end

    def budget(gpu, plan)
      return "GPU #{gpu.index} is not an RDNA3 Radeon that Vulkan lists: budget not checked" unless gpu.device
      reserve = @config['vram-reserve']
      left = gpu.limit-plan.total
      format('%s: %.2f GiB free%s, %s', gpu, (gpu.limit+reserve*1024**2)/Plan::GIB, (" less #{number(reserve)} MiB in reserve" if reserve.positive?),
             left.negative? ? format('%.2f too little: the model will not load', -left/Plan::GIB) : format('%.2f left', left/Plan::GIB))
    end

    # short: [[gpu, plan], ...] (#short_of).
    def describe(short)
      return if short.empty?
      gpu, plan = short.max_by { |g, p| p.total-g.limit }
      text = format("The settings need %.2f GiB on %s, which has %.2f GiB for them.\n", plan.total/Plan::GIB, gpu, [gpu.limit, 0].max/Plan::GIB)
      text << format("Other programs hold %.2f GiB of it.\n", (gpu.most-gpu.limit)/Plan::GIB) if gpu.most-gpu.limit > 64*1024**2
      text << "What would help:\n" << remedies(plan, gpu.limit).map { |remedy| "  #{remedy}\n" }.join
      text << '--no-vram-check starts the server all the same.'
    end

    # Settings that take less than plan, with how much, from plans of their own.
    def remedies(plan, limit)
      list = []
      slots, context = plan.slots, plan.context
      # Two shapes that prefill alike differ by their tokens alone.
      if (less = make_plan(slots, context*3/4))
        token = (plan.total-less.total).fdiv(context-less.context)
        fits = (context - (plan.total-limit)/token).floor / slots / 1000 * 1000
        advice = +format('fewer tokens: %.2f GiB less for each 100,000', token*100_000/Plan::GIB)
        if fits >= 4096 && fits_in?(slots, fits*slots, limit)
          advice << (@config.even? ? "; --slot-context #{fits} fits" : "; #{slots}x#{fits} fits")
        end
        list << advice
      end
      list << format('no --draft: %.2f GiB less', plan.drafter/Plan::GIB) if plan.drafter.positive?
      if slots > 1 && (less = make_plan(slots-1, context))
        list << (@config.even? ? format('--slots %d with the same --context-size: %.2f GiB less', slots-1, (plan.total-less.total)/Plan::GIB)
                               : format('%d slots with the same tokens in all: %.2f GiB less', slots-1, (plan.total-less.total)/Plan::GIB))
      end
      if @config['loop-on-request'] && (less = make_plan(slots, context, looped: nil, loop_context: nil))
        list << format('no --loop-on-request: %.2f GiB less', (plan.total-less.total)/Plan::GIB)
      end
      list
    end

    def cache
      least, most = @config['cache-size'], @config['cache-size-max']
      gib = ->(mib) { format('%g', (mib/1024.0).round(1)) }
      least < most ? "#{gib[least]} to #{gib[most]} GiB" : "#{gib[least]} GiB"
    end

    def count(n, word) = "#{n} #{word}#{'s' unless n == 1}"
    def number(n) = n.to_s.gsub(/(?<=\d)(?=(\d{3})+\z)/, ',')
  end
end
