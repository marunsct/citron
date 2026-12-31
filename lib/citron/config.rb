require_relative 'options'

module Citron
  module Options
    # The options of a YAML file and the presets it defines. Only the text of
    # each value is taken from YAML, and read as the command line would read
    # it: YAML itself would make 12 of "gpu: 1,2" and false of "reasoning: off".
    ConfigFile = Struct.new(:options, :presets) do
      def self.read(path)
        text = File.read(path, encoding: 'UTF-8')
        require 'psych'
        documents = Psych.parse_stream(text, filename: path).children
        raise Error, "#{path}: expected one YAML document" if documents.size > 1
        new(*FileReader.new(path).root(documents.first&.root))
      rescue SystemCallError => e
        raise Error, "cannot read the config file: #{e.message}"
      rescue Psych::SyntaxError => e
        raise Error, "#{path}:#{e.line}: #{[e.problem, e.context].compact.join(' ')}"
      rescue ArgumentError => e
        raise Error, "#{path}: #{e.message}"
      end
    end
    ConfigFile::NONE = ConfigFile.new({}, {}).freeze

    class FileReader
      TRUE, FALSE = %w[true yes on], %w[false no off]

      def initialize(path) = @path = path

      def root(node)
        return [{}, {}] if node.nil? || empty?(node)
        presets = {}
        options_by_gpu = nil
        options = settings(pairs(node, 'the file')) do |key, value|
          case key
          when 'presets'
            pairs(value, 'presets').each { |name, body| presets[name.value] = preset(name, body) } unless empty?(value)
          when 'gpus' then options_by_gpu = gpus(value) unless empty?(value)
          else next false
          end
          true
        end
        options['gpus'] = options_by_gpu if options_by_gpu
        [options, presets]
      end

      private

      # Options that a GPU may have for itself.
      PER_GPU = %w[slots slot-context context-size].freeze

      def gpus(node)
        pairs(node, 'gpus').to_h do |gpu, body|
          fail_at(gpu, "expected a GPU index, not '#{gpu.value}'; --list-gpus shows them") unless gpu.value.match?(/\A[0-9]+\z/)
          own = settings(pairs(body, "GPU #{gpu.value}")) do |key, value|
            next if PER_GPU.include?(key)
            fail_at(value, "a GPU of its own takes #{PER_GPU.join(', ')}, not #{key}")
          end
          fail_at(body, "GPU #{gpu.value} takes one shape, such as 4x170000") unless own['slots'].nil? || own['slots'].is_a?(Slots)
          [gpu.value.to_i, own]
        end
      end

      def preset(name, body)
        fail_at(name, "a preset's name may not have a +") if name.value.include?('+')
        fail_at(name, "'#{name.value}' is a built-in preset; choose another name") if Presets::BUILT_IN.key?(name.value)
        settings(pairs(body, "preset #{name.value}")) { |key, _| fail_at(body, 'a preset cannot name another') if key == 'preset' }
      end

      # The options among pairs. Those the block takes (true) are not.
      def settings(pairs)
        pairs.each_with_object({}) do |(key, value), options|
          next if yield(key.value, value) == true
          options[key.value] = setting(key, value)
        end
      end

      def setting(key, node)
        name = key.value
        option = BY_NAME[name] or fail_at(key, "unknown setting '#{name}'#{hint(name)}")
        fail_at(key, "#{name} belongs on the command line") if option.command
        text = text(option, node)
        word = text.downcase
        if !option.valued? || (option.optional? && (TRUE + FALSE).include?(word))
          fail_at(node, "#{name} takes true or false") unless (TRUE + FALSE).include?(word)
          return option.valued? && TRUE.include?(word) ? BARE : TRUE.include?(word)
        end
        text = text.sub(/\A~(?=\/|\z)/) { Dir.home } if option.path
        Options.parse(["--#{name}=#{text}"], file: true).fetch(name)
      rescue OptionParser::ParseError => e
        fail_at(node, "#{name}: #{text} is not a valid value#{" (#{e.why.delete_prefix("#{name} ")})" if e.is_a?(Invalid)}")
      end

      def text(option, node)
        case node
        when Psych::Nodes::Scalar
          fail_at(node, "#{option.name} has no value") if empty?(node)
          node.value
        when Psych::Nodes::Sequence
          fail_at(node, "#{option.name} takes one value") unless option.list && node.children.all?(Psych::Nodes::Scalar)
          node.children.map(&:value).join(',')
        else fail_at(node, "#{option.name} takes one value")
        end
      end

      def hint(name)
        positive = name.delete_prefix('no-')
        return ". Write #{positive}: false" if positive != name && BY_NAME[positive]&.type == :switch
        Options.suggestion(name, TABLE.reject(&:command).map(&:name)) || '. citron --help lists them'
      end

      def pairs(node, what)
        fail_at(node, "expected settings (name: value) in #{what}") unless node.is_a?(Psych::Nodes::Mapping)
        seen = {}
        node.children.each_slice(2).to_a.each do |key, _|
          fail_at(key, 'expected a name') unless key.is_a?(Psych::Nodes::Scalar)
          fail_at(key, "#{key.value} is there twice") if seen[key.value]
          seen[key.value] = true
        end
      end

      # Nothing after the colon, null, {} or [].
      def empty?(node)
        case node
        when Psych::Nodes::Scalar then !node.quoted && ['', '~', 'null'].include?(node.value)
        when Psych::Nodes::Alias then false
        else node.children.empty?
        end
      end

      def fail_at(node, message) = raise(Error, "#{@path}:#{node.start_line+1}: #{message}")
    end
  end

  # What every option comes to, and why: the value that comes first of the
  # command line, the config file, the preset and the default.
  class Config
    # The preset's name, if any.
    attr_reader :preset

    # What a GPU (nil: the default one) gets: slots, tokens for each and for
    # all. count or context is :auto where Setup has yet to work it out.
    # count_from, context_from: where they come from, nil for the defaults.
    Shape = Struct.new(:gpu, :count, :context, :size, :count_from, :context_from) do
      def auto? = [count, context].include?(:auto)
      def like?(other) = [count, context, size] == [other.count, other.context, other.size]
      def to_s = "#{count}x#{context}"
    end
    attr_reader :shapes

    # layers: [[:flag, options], [:file, options], [:preset, options]] with
    # values as Options.parse reads them, and by GPU index under gpus.
    def initialize(layers, preset: nil, devices: -> { [] })
      @preset = preset
      @layers = layers.map { |source, given| [source, tidy(given)] }
      @values, @sources = {}, {}
      Options::TABLE.each do |option|
        value, source = pick(option)
        @values[option.name], @sources[option.name] = value, source if source
      end
      settle_gpus(devices)
      settle(gpus.each_with_index.map { |gpu, i| shape(gpu, i) })
    end

    # The same settings with these shapes, in which nothing is :auto any more.
    def with_shapes(shapes) = dup.tap { |config| config.send(:settle, shapes) }

    def [](name)
      @values.fetch(name) do
        default = Options::BY_NAME.fetch(name).default
        default.respond_to?(:call) ? default.call(self) : default
      end
    end

    # :flag, :file, :preset or :default.
    def source(name) = @sources.fetch(name, :default)
    def given?(name) = @sources.key?(name)

    def listen? = !!self['listen']
    # nil (the default GPU), an index or a list. --gpu all leaves :all where
    # there is no GPU to name, which only --print-config allows.
    def gpus = self['gpu'].then { |gpu| gpu.is_a?(Array) ? gpu : [gpu] }
    def multi? = gpus.size > 1
    # The slots of each GPU, the tokens of all of them together and of each: a
    # number, or an array with one for each GPU if they differ.
    def slots = each_gpu(&:count)
    def context_size = each_gpu(&:size)
    def slot_context = each_gpu(&:context)
    # Whether every GPU has the same slots.
    def even? = shapes.all? { |shape| shape.like?(shapes.first) }
    def auto? = shapes.any?(&:auto?)

    # What stops these settings from working, before anything is loaded.
    def check!
      raise Options::Usage, 'missing required option: --model PATH' unless self['model']
      if listen?
        raise Options::Usage, 'Stdin generation options cannot be used with --listen' unless arguments(:stdin).empty?
      elsif !self['print-config']
        raise Options::Usage, 'A list of GPUs requires --listen' if multi?
        raise Options::Usage, 'Server options require --listen' unless arguments(:server).empty?
        raise Options::Usage, '--slot-context auto requires --listen' if auto?
        return self
      end
      raise Options::Usage, 'draft file not found' if self['draft'] && !File.file?(self['draft'])
      raise Options::Error, 'loop-on-request needs an adapter: add --looped FILE' if self['loop-on-request'] && !self['looped']
      raise Options::Error, 'draft-copy needs a drafter: add --draft FILE' if self['draft-copy'] && !self['draft']
      shapes.each do |shape|
        next if shape.auto? || shape.context.positive?
        raise Options::Error, "each slot must hold at least one token: --context-size #{shape.size} for #{shape.count} slots"
      end
      self
    end

    # What Server.listen gets: the model, and options of which only those
    # somebody gave are named, so that the server's own defaults hold.
    def server_arguments
      options = shared.merge(max_output_tokens: self['max-output-tokens'], **arguments(:sampling), **arguments(:server))
      options[:host], options[:port] = self['listen'] if @layers.any? { |_, given| given['listen'].is_a?(Array) }
      [self['model'], options]
    end

    # What Generation.run gets besides the prompt: the model, the limit and options.
    def generation_arguments
      [self['model'], self['max-output-tokens'], shared.merge(**arguments(:sampling), **arguments(:stdin))]
    end

    # For /props: every setting by name. Files go by their last name, and
    # secrets are only said to be set.
    def to_h
      shown.to_h do |option|
        value = self[option.name]
        value = !value.nil? if option.secret
        value = File.basename(value) if option.path && value.is_a?(String)
        value = value.join(':') if option.name == 'listen' && value
        [option.name, value]
      end
    end

    # Where each value that somebody gave comes from.
    def sources = shown.filter_map { |option| [option.name, source(option.name)] if given?(option.name) }.to_h

    # --print-config: every value and where it comes from.
    def table
      rows = shown.map { |option| [option, display(option), given?(option.name) ? source(option.name).to_s : 'default'] }
      width = rows.map { |_, value, _| value.size }.select { |size| size <= 40 }.max
      rows.group_by { |option, _, _| option.group }.map do |group, members|
        "#{group}\n" + members.map { |option, value, source| format("  %-28s %-#{width}s  %s\n", option.name, value, source) }.join
      end.join("\n")
    end

    private

    # The options worth telling of a server.
    def shown
      Options::TABLE.reject do |option|
        option.name == 'parallel' || (option.command && option.name != 'config') || (option.to == :stdin && !given?(option.name))
      end
    end

    def display(option)
      value = self[option.name]
      return value ? '(set)' : 'off' if option.secret
      case value
      when nil
        return 'off' if option.optional? || option.shown == 'off'
        option.shown ? "(#{option.shown})" : '-'
      when true then 'on'
      when false then 'off'
      when Array then value.join(option.name == 'listen' ? ':' : ',')
      else value.to_s
      end
    end

    def shared
      {context_size: context_size, gpu_index: self['gpu'], draft: self['draft'], looped: self['looped'], langfix: !!self['langfix']}
    end

    # The given options that go to one place, by the names they have there.
    def arguments(place)
      Options::TABLE.each_with_object({}) do |option, all|
        next unless option.to == place && given?(option.name)
        value = self[option.name]
        # An option in brackets that the config file turned off.
        next if value == false && option.optional?
        all[option.key] = option.name == 'slots' ? slots : value
      end
    end

    # One layer, with --parallel N as --slots N and its contradictions refused.
    def tidy(given)
      given = given.dup
      if (parallel = given.delete('parallel'))
        raise Options::Error, 'give --slots or --parallel, not both' if given.key?('slots')
        given['slots'] = Options::Slots.new(parallel)
      end
      [given, *given['gpus']&.values].each { |own| check_context(own) }
      given
    end

    def check_context(given)
      slots = given['slots']
      slots = slots.is_a?(Hash) ? slots.values : [*(slots.is_a?(Options::Slots) ? [slots] : slots)]
      if (shape = slots.find(&:context)) && (other = %w[slot-context context-size].find { |name| given.key?(name) })
        raise Options::Error, "--slots #{given['slots'].is_a?(Options::Slots) ? shape : "...#{shape}..."} says how many tokens a slot has; leave out --#{other}"
      end
      raise Options::Error, 'give --slot-context (tokens per slot) or --context-size (for all slots), not both' if given.key?('slot-context') && given.key?('context-size')
    end

    # The slots and the context that gpu, at this place in the list, gets: each
    # from the first layer that says it. What a file has under gpus goes
    # before the rest of that file.
    def shape(gpu, place)
      layers = @layers.flat_map { |source, given| [[source, given['gpus']&.[](gpu) || {}], [source, given]] }
      layers = layers.map { |source, given| [source, given, slots_for(gpu, place, given['slots'])] }
      count_from, _, slots = layers.find { |_, _, slots| slots }
      complain_about(gpu) unless slots
      count = slots&.count || Options::BY_NAME['slots'].default
      context_from, given, slots = layers.find { |_, given, slots| slots&.context || given.key?('slot-context') || given.key?('context-size') }
      if (each = slots&.context || given&.[]('slot-context'))
        size = count*each unless [count, each].include?(:auto)
        return Shape.new(gpu, count, each, size, count_from, context_from)
      end
      raise Options::Error, '--slots auto needs --slot-context TOKENS: what each slot has to hold' if count == :auto
      size = given ? given['context-size'] : Options::BY_NAME['context-size'].default
      Shape.new(gpu, count, size/count, size, count_from, context_from)
    end

    # What a layer's slots say of gpu, or nil.
    def slots_for(gpu, place, slots)
      return slots if slots.nil? || slots.is_a?(Options::Slots)
      # No GPU to name: show one of them.
      return Array(slots.is_a?(Hash) ? slots.values : slots).first if gpu == :all
      if slots.is_a?(Hash)
        extra = slots.keys - gpus
        raise Options::Error, "--slots names GPU #{extra.first}, which --gpu does not" unless extra.empty?
        return slots[gpu]
      end
      raise Options::Error, "--slots #{slots.join(',')} is for #{slots.size} GPUs, and --gpu names #{gpus.size}" if slots.size > gpus.size
      slots[place] || slots.last
    end

    # The default of one slot is no answer where the other GPUs were given theirs.
    def complain_about(gpu)
      return unless multi? && @layers.any? { |_, given| given['slots'] || given['gpus']&.slice(*gpus)&.values&.any? { |own| own['slots'] } }
      raise Options::Error, "GPU #{gpu} has no slots: name them for each GPU, or for all"
    end

    def each_gpu(&part) = even? ? part.call(shapes.first) : shapes.map(&part)

    def pick(option)
      bare = nil
      @layers.each do |source, given|
        next unless given.key?(option.name)
        value = given[option.name]
        # Turned on without a value: use the one of a layer below.
        next bare ||= source if value.equal?(Options::BARE)
        return bare ? [option.bare, bare] : [false, source] if value == false && option.optional?
        return [value, source]
      end
      [option.bare, bare] if bare
    end

    # Take shapes for the GPUs, and what follows from them.
    def settle(shapes)
      if shapes.any? { |shape| shape.count == :auto && shape.context == :auto }
        raise Options::Error, '--slots auto and --slot-context auto leave nothing to go by: give a number for one of them'
      end
      @shapes = shapes.freeze
      @values, @sources = @values.dup, @sources.dup
      # As one word, unless every GPU has the same.
      @values['slots'] = even? ? slots : shapes.map { |shape| "#{shape.gpu}=#{shape}" }.join(',')
      @values['slot-context'], @values['context-size'] = slot_context, context_size
      from = {'slots' => :count_from, 'slot-context' => :context_from, 'context-size' => :context_from}
      from.each { |name, field| @sources[name] = shapes.filter_map(&field).first }
      @sources.compact!
      settle_preset if preset
      @values.freeze
      @sources.freeze
    end

    def settle_gpus(devices)
      return unless self['gpu'] == :all
      # Not before: this loads the native extension.
      require_relative 'devices'
      indexes = Devices.usable(devices.call).map { |device| device[:index] }
      if indexes.empty?
        raise Options::Error, '--gpu all found no RDNA3 Radeon (see --list-gpus)' unless self['print-config'] || self['list-gpus']
      else
        @values['gpu'] = indexes.size == 1 ? indexes.first : indexes
      end
    end

    # A preset raises what should follow the number of slots.
    def settle_preset
      return if auto?
      total = shapes.sum(&:count)
      {'queue-depth' => 2*total, 'cache-sessions' => [4, (2.0*total/gpus.size).ceil].max}.each do |name, value|
        @values[name], @sources[name] = value, :preset unless given?(name)
      end
    end
  end
end
