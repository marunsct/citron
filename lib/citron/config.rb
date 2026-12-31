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
        options = settings(pairs(node, 'the file')) do |key, value|
          case key
          when 'presets'
            pairs(value, 'presets').each { |name, body| presets[name.value] = preset(name, body) } unless empty?(value)
          when 'gpus'
            fail_at(value, 'gpus: needs per-GPU slots, which this version does not have; every GPU takes the same settings') unless empty?(value)
          else next false
          end
          true
        end
        [options, presets]
      end

      private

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

    # layers: [[:flag, options], [:file, options], [:preset, options]] with
    # values as Options.parse reads them.
    def initialize(layers, preset: nil, devices: -> { [] })
      @preset = preset
      @layers = layers.map { |source, given| [source, shape(given)] }
      @values, @sources = {}, {}
      Options::TABLE.each do |option|
        value, source = pick(option)
        @values[option.name], @sources[option.name] = value, source if source
      end
      settle_context
      settle_gpus(devices)
      settle_preset if preset
      @values.freeze
      @sources.freeze
    end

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
    def slots = self['slots']
    # Tokens of all slots of a GPU, and of each.
    def context_size = self['context-size']
    def slot_context = context_size / slots

    # What stops these settings from working, before anything is loaded.
    def check!
      raise Options::Usage, 'missing required option: --model PATH' unless self['model']
      if listen?
        raise Options::Usage, 'Stdin generation options cannot be used with --listen' unless arguments(:stdin).empty?
      elsif !self['print-config']
        raise Options::Usage, 'A list of GPUs requires --listen' if multi?
        raise Options::Usage, 'Server options require --listen' unless arguments(:server).empty?
        return self
      end
      raise Options::Usage, 'draft file not found' if self['draft'] && !File.file?(self['draft'])
      raise Options::Error, 'loop-on-request needs an adapter: add --looped FILE' if self['loop-on-request'] && !self['looped']
      raise Options::Error, 'draft-copy needs a drafter: add --draft FILE' if self['draft-copy'] && !self['draft']
      raise Options::Error, "each slot must hold at least one token: --context-size #{context_size} for #{slots} slots" unless slot_context.positive?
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
        all[option.key] = value
      end
    end

    # --parallel N, --slots N and --slots NxTOKENS as slots and slot-context.
    def shape(given)
      given = given.dup
      if (parallel = given.delete('parallel'))
        raise Options::Error, 'give --slots or --parallel, not both' if given.key?('slots')
        given['slots'] = Options::Slots.new(parallel)
      end
      if (slots = given['slots'])
        raise Options::Error, 'slots for each GPU by itself are not supported yet: give one shape for all, such as --slots 4x170000' if slots.is_a?(Hash)
        given['slots'] = slots.count
        if slots.context
          other = %w[slot-context context-size].find { |name| given.key?(name) }
          raise Options::Error, "--slots #{slots.count}x#{slots.context} says how many tokens a slot has; leave out --#{other}" if other
          given['slot-context'] = slots.context
        end
      end
      raise Options::Error, 'give --slot-context (tokens per slot) or --context-size (for all slots), not both' if given.key?('slot-context') && given.key?('context-size')
      given
    end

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

    # One of --slot-context and --context-size decides: the one that the
    # higher layer names. The other follows.
    def settle_context
      _, given = @layers.find { |_, options| options.key?('slot-context') || options.key?('context-size') }
      if given&.key?('slot-context')
        @values['context-size'], @sources['context-size'] = slots*self['slot-context'], @sources['slot-context']
      else
        @values['slot-context'] = context_size / slots
        @sources['slot-context'] = @sources['context-size'] if given
      end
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
      {'queue-depth' => 2*slots*gpus.size, 'cache-sessions' => [4, 2*slots].max}.each do |name, value|
        @values[name], @sources[name] = value, :preset unless given?(name)
      end
    end
  end
end
