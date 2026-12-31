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

    attr_reader :config, :plan, :gpus

    # devices and model are looked up unless given.
    def initialize(config, devices: nil, model: nil)
      @config = config
      devices ||= list_devices
      @none = devices.none? { |device| device[:usable] }
      @gpus = choose(devices)
      @model = model
      @plan = make_plan
    end

    def requests = @config.slots * @config.gpus.size

    # The settings in one sentence.
    def sentence
      gpus, slots = @config.gpus.size, @config.slots
      text = "#{count(gpus, 'GPU')} x #{count(slots, 'slot')} = #{count(requests, 'request')}, up to #{number(@config.slot_context)} tokens#{' each' if requests > 1}"
      text << "; queue #{@config['queue-depth']}; cache #{cache}"
      if @config['looped']
        text << (@config['loop-on-request'] ? "; 1 looped request per GPU, up to #{number([@config['loop-on-request'], @config.slot_context].min)} tokens" : '; every request loops')
      end
      text
    end

    # The sentence and the plan, for people.
    def report = [sentence, @plan ? table : "No memory plan: #{@failure}"].join("\n")

    # Why the plan does not fit a GPU, and what would make it; nil if it does.
    def problem = @problem ||= describe(short_of(&:limit))
    # Whether there is a plan, and every GPU has room for it.
    def fits? = !!@plan && short_of(&:limit).empty?

    # Why the server should not start: a GPU that could never hold this, or
    # none that can now. If other programs hold the memory of some GPUs, the
    # others serve, as when loading one fails.
    def refusal
      return unless @config['vram-check'] && @plan
      never = short_of(&:most)
      now = short_of(&:limit)
      return describe(never) unless never.empty?
      return problem if !now.empty? && now.size == @gpus.size
      nil
    end

    # For /props: the plan of each GPU, in bytes.
    def to_a = @plan ? @gpus.map { |gpu| {gpu: gpu.index, **@plan.to_h, available: gpu.limit} } : []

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

    # The layout code reads the model's directory, not its weights. Without
    # a plan the server still starts, and says itself what is wrong.
    def make_plan(**changes)
      @model ||= GGUF.new(@config['model'])
      Generation.validate_model(@model, @config.slot_context)
      Plan.for(@model, **{slots: @config.slots, context: @config.context_size, draft: @config['draft'], looped: @config['looped'],
                          loop_context: @config['loop-on-request'] || nil, langfix: !!@config['langfix'], batched: @config['batch-decode']}.merge(changes))
    rescue StandardError => e
      @failure = e.message
      nil
    end

    def short_of
      return [] unless @plan
      @gpus.select { |gpu| (limit = yield(gpu)) && @plan.total > limit }
    end

    def table
      labels = {weights: 'Weights', kv: "KV cache, #{@plan.slots} x #{number(@config.slot_context)} tokens", state: 'Recurrent states',
                scratch: 'Working memory', head: 'Output projection', drafter: 'Drafter', loop: 'Passes two and three'}
      rows = labels.filter_map { |part, label| [label, @plan[part]] if @plan[part].positive? } << ['Total', @plan.total]
      width = rows.map { |label, _| label.size }.max
      text = +"Memory plan#{' for each GPU' if @gpus.size > 1}, GiB\n"
      rows.each { |label, bytes| text << format("  %-#{width}s  %6.2f\n", label, bytes/Plan::GIB) }
      return text << 'No GPU found: budget not checked' if @none
      reserve = @config['vram-reserve']
      text << @gpus.map do |gpu|
        next "GPU #{gpu.index} is not an RDNA3 Radeon that Vulkan lists: budget not checked" unless gpu.device
        left = gpu.limit-@plan.total
        format('%s: %.2f GiB free%s, %s', gpu, (gpu.limit+reserve*1024**2)/Plan::GIB, (" less #{number(reserve)} MiB in reserve" if reserve.positive?),
               left.negative? ? format('%.2f too little: the model will not load', -left/Plan::GIB) : format('%.2f left', left/Plan::GIB))
      end.join("\n")
    end

    def describe(gpus)
      return if gpus.empty?
      gpu = gpus.min_by(&:limit)
      text = format("The settings need %.2f GiB on %s, which has %.2f GiB for them.\n", @plan.total/Plan::GIB, gpu, [gpu.limit, 0].max/Plan::GIB)
      text << format("Other programs hold %.2f GiB of it.\n", (gpu.most-gpu.limit)/Plan::GIB) if gpu.most-gpu.limit > 64*1024**2
      text << "What would help:\n" << remedies(gpu.limit).map { |remedy| "  #{remedy}\n" }.join
      text << '--no-vram-check starts the server all the same.'
    end

    # Settings that take less, with how much, from plans of their own.
    def remedies(limit)
      list = []
      slots, context = @plan.slots, @plan.context
      # Two shapes that prefill alike differ by their tokens alone.
      if (less = make_plan(context: context*3/4))
        token = (@plan.total-less.total).fdiv(context-less.context)
        fits = (context - (@plan.total-limit)/token).floor / slots / 1000 * 1000
        advice = +format('fewer tokens: %.2f GiB less for each 100,000', token*100_000/Plan::GIB)
        advice << "; --slot-context #{fits} fits" if fits >= 4096 && make_plan(context: fits*slots)&.total&.<=(limit)
        list << advice
      end
      list << format('no --draft: %.2f GiB less', @plan.drafter/Plan::GIB) if @plan.drafter.positive?
      if slots > 1 && (less = make_plan(slots: slots-1))
        list << format('--slots %d with the same --context-size: %.2f GiB less', slots-1, (@plan.total-less.total)/Plan::GIB)
      end
      if @config['loop-on-request'] && (less = make_plan(looped: nil, loop_context: nil))
        list << format('no --loop-on-request: %.2f GiB less', (@plan.total-less.total)/Plan::GIB)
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
