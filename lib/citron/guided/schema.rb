require 'digest'
require 'json'
require_relative '../errors'
require_relative 'acceptor'

module Citron
  module Guided
    # JSON as the model may write it. Every node both reads JSON text byte by
    # byte and checks a parsed value (#valid?).
    module Json
      HEX = '0123456789abcdefABCDEF'.freeze
      DIGITS = '0123456789'.freeze

      # Blanks between two parts. Bounded, or a model that likes newlines
      # would never go on.
      MOST_BLANKS = 96
      BLANK = (0..MOST_BLANKS).reduce(nil) do |after, _|
        Machine.new(done: true).tap { |state| state.on(" \n\r\t", after) if after }
      end

      # The rest of a string, after its opening quote. \u escapes of
      # surrogates come in pairs only.
      def self.text_after_quote
        inside, escape, *hex = Array.new(5) { Machine.new }
        after_d, high, last, slash, low, low_d = Array.new(6) { Machine.new }
        inside.on((0x20..0xff).to_a, inside).on('"', :end).on('\\', escape)
        escape.on('"\\/bfnrt', inside).on('u', hex[0])
        # A backslash that begins no escape was meant as one, as in \d.
        escape.lead = [CLOSING, '\\', nil]
        hex[0].on(HEX.delete('dD'), hex[1]).on('dD', after_d)
        after_d.on('01234567', hex[2]).on('89abAB', high)
        hex[1].on(HEX, hex[2])
        # hex[2] reads the third digit; the fourth has a state of its own.
        fourth = Machine.new.on(HEX, inside)
        hex[2].on(HEX, fourth)
        high.on(HEX, last)
        last.on(HEX, slash)
        slash.on('\\', low)
        low.on('u', low_d)
        low_d.on('dD', Machine.new.on('cdefCDEF', hex[2]))
        inside
      end
      private_class_method :text_after_quote

      STRING = Machine.new.on('"', text_after_quote)

      # Bounded too: twenty digits hold any 64-bit integer, and two digits of
      # exponent keep a number finite.
      def self.number(fraction:)
        exponent = Machine.new(done: true)
        first = Machine.new(done: true).on(DIGITS, exponent)
        power = Machine.new.on('+-', Machine.new.on(DIGITS, first)).on(DIGITS, first)
        decimals = (1..17).reduce(nil) do |after, _|
          Machine.new(done: true).on('eE', power).tap { |state| state.on(DIGITS, after) if after }
        end
        point = Machine.new.on(DIGITS, decimals)
        tail = ->(state) { fraction ? state.on('.', point).on('eE', power) : state }
        whole = (1..20).reduce(nil) do |after, _|
          tail.(Machine.new(done: true)).tap { |state| state.on(DIGITS, after) if after }
        end
        zero = tail.(Machine.new(done: true))
        Machine.new.on('0', zero).on('123456789', whole).on('-', Machine.new.on('0', zero).on('123456789', whole))
      end
      private_class_method :number

      INTEGER = number(fraction: false)
      NUMBER = number(fraction: true)

      # A value read by one terminal, and the test for it.
      class Scalar < Choice
        def initialize(terminal, &test)
          super([terminal])
          @test = test
        end

        def valid?(value) = @test.(value)
      end

      # One of these values, spelled as JSON.generate does.
      class Values < Choice
        attr_reader :values

        def initialize(values)
          super(values.map { |value| Literal.of(JSON.generate(value)) })
          @values = values
        end

        def valid?(value) = @values.include?(value)
      end

      class Union < Choice
        attr_reader :nodes
        def valid?(value) = @nodes.any? { |node| node.valid?(value) }
      end

      class List
        def initialize(item) = @item = item
        def terminal? = false
        def valid?(value) = value.is_a?(Array) && value.all? { |item| @item.valid?(item) }

        def expand(rest)
          yield Cell.chain([OPEN, BLANK], Cell.new(Choice.new([CLOSE]), rest))
          more = More.new(@item)
          yield Cell.chain([OPEN, BLANK, @item, BLANK, more], rest)
        end

        # After an item.
        More = Struct.new(:item) do
          def terminal? = false

          def expand(rest)
            yield Cell.new(CLOSE, rest)
            yield Cell.chain([COMMA, BLANK, item, BLANK, self], rest)
          end
        end
        OPEN, CLOSE, COMMA = Literal.of('['), Literal.of(']', CLOSING), Literal.of(',', Guided::COMMA)
      end

      # properties: name => node; required: names among them; additional: the
      # node of other properties, or nil for none.
      class Record
        OPEN, CLOSE, COMMA, COLON = Literal.of('{'), Literal.of('}', CLOSING), Literal.of(',', Guided::COMMA), Literal.of(':')
        attr_reader :properties, :required, :additional

        def initialize(properties, required, additional)
          @properties, @required, @additional = properties, required, additional
          names = properties.keys
          @needed = required.sum { |name| 1 << names.index(name) }
          @keys = names.each_with_index.map { |name, i| Literal.of(JSON.generate(name), rank(i), self) }
          @nodes = properties.values
          @other = Machine.new.on('"', OtherName.new(names, '"')).tap { |state| state.lead = [NEVER, nil, self] } if additional
        end

        # Of the property in this place (Terminal#lead).
        def rank(place) = @needed[place] == 1 ? Guided.required(place) : Guided.optional(place)

        def terminal? = false
        def expand(rest) = yield(Cell.chain([OPEN, BLANK, Members.new(self, 0, true)], rest))

        def valid?(value)
          value.is_a?(Hash) && @required.all? { |name| value.key?(name) } &&
            value.all? { |name, item| (node = @properties[name] || @additional) && node.valid?(item) }
        end

        # used: a bit for each property already written; none comes twice.
        def members(rest, used, first)
          yield Cell.new(CLOSE, rest) if used & @needed == @needed
          lead = first ? [] : [COMMA, BLANK]
          @keys.each_with_index do |key, i|
            next if used[i] == 1
            yield Cell.chain([*lead, key, BLANK, COLON, BLANK, @nodes[i], BLANK, Members.new(self, used | 1 << i, false)], rest)
          end
          return unless @other
          yield Cell.chain([*lead, @other, BLANK, COLON, BLANK, @additional, BLANK, Members.new(self, used, false)], rest)
        end

        # Where the next property or the end comes.
        Members = Struct.new(:record, :used, :first) do
          def terminal? = false
          def expand(rest, &block) = record.members(rest, used, first, &block)
        end
      end

      # The name of an undeclared property, up to finish: any but the declared
      # ones, which have schemas of their own. No escapes, which could spell a
      # declared one.
      class OtherName < Terminal
        def initialize(names, finish, read = ''.b)
          @names, @finish, @read = names, finish, read
          @open = names.any? { |name| name.b.start_with?(read) }
        end

        # Once it is begun, only the model knows how it goes on.
        def lead = ([NEVER, nil, nil] if @read.empty?)

        def step(byte)
          return @names.any? { |name| name.b == @read } || @read.empty? ? nil : :end if byte == @finish.ord
          return if byte < 0x20 || byte == 0x5c || (@finish == '>' && [0x3c, 0x3e].include?(byte))
          return self unless @open || @read.empty?
          OtherName.new(@names, @finish, @read + byte.chr)
        end
      end

      # Any JSON value, objects and arrays at most depth deep.
      class Anything
        DEPTH = 32
        def self.of(depth = DEPTH) = (@made ||= {})[depth] ||= new(depth)
        def initialize(depth) = @depth = depth
        def terminal? = false
        def valid?(_value) = true
        def expand(rest) = nodes.each { |node| yield Cell.new(node, rest) }

        private

        def nodes
          @nodes ||= begin
            inner = Anything.of(@depth-1) if @depth.positive?
            [STRING, NUMBER, CONSTANT, *(inner ? [List.new(inner), Record.new({}, [], inner)] : [])]
          end
        end
      end

      CONSTANT = Values.new([true, false, nil])
      TYPES = {
        'string' => Scalar.new(STRING) { |v| v.is_a?(String) },
        'integer' => Scalar.new(INTEGER) { |v| v.is_a?(Integer) },
        'number' => Scalar.new(NUMBER) { |v| v.is_a?(Integer) || (v.is_a?(Float) && v.finite?) },
        'boolean' => Values.new([true, false]),
        'null' => Values.new([nil]),
        'object' => Record.new({}, [], Anything.of),
        'array' => List.new(Anything.of)
      }.freeze
    end

    # Compiled forms by the JSON of what they were made from: agents send the
    # same schemas and tools with every turn.
    class Compiled
      SIZE = 64
      def initialize = (@lock, @made = Mutex.new, {})

      def fetch(source, field)
        id = begin
          Digest::SHA256.digest(JSON.generate([source]))
        rescue JSON::GeneratorError, JSON::NestingError
          raise RequestError.new('the schema holds invalid text or a number out of range', param: field)
        end
        found = @lock.synchronize { @made[id] = @made.delete(id) if @made.key?(id) }
        return found if found
        made = yield
        @lock.synchronize do
          @made[id] = made
          @made.shift while @made.size > SIZE
        end
        made
      end
    end

    # Compiles the part of JSON Schema that can be held to while sampling.
    # Anything else is refused by name: a reply that silently ignored a
    # keyword would look checked and not be.
    class Schema
      ANNOTATIONS = %w[title description default examples example deprecated readOnly writeOnly $schema $id $comment $defs definitions].freeze
      KEYWORDS = %w[type properties required additionalProperties items enum const anyOf $ref].freeze
      CACHE = Compiled.new
      private_constant :CACHE

      # The node for schema (Json); field names the request's part for errors.
      def self.compile(schema, field) = CACHE.fetch(schema, field) { new(schema, field).root }

      def initialize(schema, field)
        @schema, @field, @refs = schema, field, {}
      end

      def root = node(@schema, '')

      private

      def node(schema, path)
        return Json::Anything.of if schema == true
        broken('expected a schema object', path) unless schema.is_a?(Hash)
        keys = schema.keys - ANNOTATIONS
        unknown = (keys - KEYWORDS).first
        unsupported(unknown, path) if unknown
        return Json::Anything.of if keys.empty?
        if schema.key?('$ref')
          unsupported("$ref next to #{(keys - ['$ref']).first}", path) if keys.size > 1
          return reference(schema['$ref'], path)
        end
        if schema.key?('anyOf')
          unsupported("anyOf next to #{(keys - ['anyOf']).first}", path) if keys.size > 1
          options = schema['anyOf']
          broken('anyOf takes a list of schemas', path) unless options.is_a?(Array) && !options.empty?
          return Json::Union.new(options.each_with_index.map { |option, i| node(option, "#{path}/anyOf/#{i}") })
        end
        types = types_of(schema, path)
        return values(schema, types, path) if schema.key?('enum') || schema.key?('const')
        nodes = types.map { |type| typed(type, schema, path) }
        nodes.size == 1 ? nodes.first : Json::Union.new(nodes)
      end

      # Without a type, the keywords that only one type has imply it.
      def types_of(schema, path)
        types = Array(schema['type'])
        broken('unknown type', path) unless types.all? { |type| Json::TYPES.key?(type) } && (!schema.key?('type') || !types.empty?)
        return types unless types.empty?
        types << 'object' if %w[properties required additionalProperties].any? { |key| schema.key?(key) }
        types << 'array' if schema.key?('items')
        types
      end

      def values(schema, types, path)
        list = schema.key?('const') ? [schema['const']] : schema['enum']
        broken('enum takes a list of values', path) unless list.is_a?(Array) && !list.empty?
        list &= schema['enum'] if schema.key?('const') && schema['enum'].is_a?(Array)
        checks = types.map { |type| typed(type, schema, path) }
        list = list.select { |value| checks.any? { |check| check.valid?(value) } } unless checks.empty?
        broken('no value is allowed', path) if list.empty?
        Json::Values.new(list.uniq)
      end

      def typed(type, schema, path)
        case type
        when 'array' then schema.key?('items') ? Json::List.new(node(schema['items'], "#{path}/items")) : Json::TYPES['array']
        when 'object' then record(schema, path)
        else Json::TYPES.fetch(type)
        end
      end

      def record(schema, path)
        declared, required = schema.fetch('properties', {}), schema.fetch('required', [])
        broken('properties takes an object', path) unless declared.is_a?(Hash)
        broken('required takes a list of names', path) unless required.is_a?(Array) && required.all?(String)
        rest = schema.fetch('additionalProperties', true)
        rest = rest == false ? nil : node(rest, "#{path}/additionalProperties")
        properties = declared.to_h { |name, value| [name, node(value, "#{path}/properties/#{name}")] }
        (required - properties.keys).each do |name|
          broken("#{name} is required but not allowed", path) unless rest
          properties[name] = rest
        end
        Json::Record.new(properties, required.uniq, rest)
      end

      def reference(ref, path)
        unsupported('$ref outside the schema', path) unless ref.is_a?(String) && ref.start_with?('#')
        unsupported('recursive $ref', path) if @refs[ref] == :open
        return @refs[ref] if @refs[ref]
        target = ref.delete_prefix('#').split('/').drop(1).reduce(@schema) do |at, name|
          name = name.gsub('~1', '/').gsub('~0', '~')
          at.is_a?(Hash) && at.key?(name) ? at[name] : broken("#{ref} is not in the schema", path)
        end
        @refs[ref] = :open
        # The whole schema is still open too.
        unsupported('recursive $ref', path) if target.equal?(@schema)
        @refs[ref] = node(target, path)
      end

      def unsupported(what, path)
        raise RequestError.new("guided output does not support #{what}#{" at #{path}" unless path.empty?}",
                               code: 'guided_schema_unsupported', param: @field)
      end

      def broken(what, path)
        raise RequestError.new("invalid schema: #{what}#{" at #{path}" unless path.empty?}", param: @field)
      end
    end
  end
end
