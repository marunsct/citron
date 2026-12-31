require_relative '../chat'
require_relative 'schema'

module Citron
  module Guided
    # A call as the chat template writes it, between the tokens <tool_call>
    # and </tool_call>:
    #
    #   <function=NAME>
    #   <parameter=NAME>
    #   VALUE
    #   </parameter>
    #   </function>
    #
    # with a declared tool, its declared parameters in any order, each once
    # at most, and every required one.
    module ToolCall
      # name, parameters: a Json::Record. strict: values follow their
      # schemas; otherwise only as far as those are supported.
      Tool = Struct.new(:name, :parameters, :strict) do
        # The parameter schema's node for key, or nil.
        def parameter(key) = parameters.properties[key] || parameters.additional
        def valid?(arguments) = parameters.valid?(arguments)

        # The JSON value that text spells, where the schema takes it as such;
        # otherwise text itself. (Chat#parse_call goes by the types alone.)
        def value(key, text)
          parsed = JSON.parse(text)
          return text if parsed.is_a?(String) || !parameter(key)&.valid?(parsed)
          # One that cannot be written back (1e999 reads as Infinity) is text.
          JSON.generate([parsed])
          parsed
        rescue JSON::ParserError, JSON::GeneratorError
          text
        end
      end

      CLOSE = '</parameter>'.freeze
      OPEN = '<parameter='.freeze

      # The text of a string parameter, blanks around it included. It may end
      # anywhere; what may not come inside it is a closing tag that leads to
      # another parameter, which Chat#parse_call would take for its end.
      TEXT = begin
        any = (0..255).to_a
        closing = Array.new(CLOSE.size) { Machine.new(done: true) }
        blank = Machine.new(done: true)
        opening = Array.new(OPEN.size-1) { Machine.new(done: true) }
        start = closing[0]
        closing.each_with_index do |state, i|
          state.on(any, start).on('<', closing[1]).on(CLOSE[i], closing[i+1] || blank)
        end
        blank.on(any, start).on(" \t\r\n\f\v", blank).on('<', opening[0])
        opening.each_with_index do |state, i|
          state.on(any, start).on('<', closing[1])
          # The last letter would complete the tag.
          state.on(OPEN[i+1], opening[i+1])
        end
        opening[0].on('/', closing[2])
        start
      end

      # Where the next parameter or the end of the call comes.
      Parameters = Struct.new(:grammar, :used) do
        def terminal? = false
        def expand(rest, &block) = grammar.parameters(rest, used, &block)
      end

      # The parameters of one tool.
      class Grammar
        FINISH = Literal.of('</function>', Guided::CLOSING)
        # After FINISH and the next parameter, since text may hold it too.
        CLOSING = Literal.of(CLOSE, Guided::COMMA)
        NEWLINE = Literal.of("\n")
        OTHER = Literal.of(OPEN, NEVER)

        def initialize(tool)
          record = tool.parameters
          @names = record.properties.keys
          @needed = record.required.sum { |name| 1 << @names.index(name) }
          @openings = @names.each_with_index.map { |name, i| Literal.of("#{OPEN}#{name}>", record.rank(i)) }
          @values = record.properties.values.map { |node| spellings(node) }
          if record.additional
            @other = Json::OtherName.new(@names, '>')
            @other_values = spellings(record.additional)
          end
        end

        def parameters(rest, used)
          yield Cell.chain([FINISH, Json::BLANK], rest) if used & @needed == @needed
          @openings.each_with_index do |opening, i|
            next if used[i] == 1
            ending = Cell.chain([CLOSING, Json::BLANK, Parameters.new(self, used | 1 << i)], rest)
            @values[i].each { |nodes| yield Cell.chain([opening, *nodes], ending) }
          end
          return unless @other
          ending = Cell.chain([CLOSING, Json::BLANK, Parameters.new(self, used)], rest)
          @other_values.each { |nodes| yield Cell.chain([OTHER, @other, *nodes], ending) }
        end

        private

        # The ways to write a value: a string as bare text, anything else as
        # JSON.
        def spellings(node)
          return [[TEXT]] if text?(node)
          (node.is_a?(Json::Union) ? node.nodes : [node]).flat_map do |option|
            next spellings(option) if option.is_a?(Json::Union)
            next [[Json::BLANK, option, Json::BLANK]] unless option.is_a?(Json::Values)
            option.values.map do |value|
              next [Json::BLANK, Literal.of(JSON.generate(value)), Json::BLANK] unless value.is_a?(String)
              [NEWLINE, *Literal.of(value), NEWLINE]
            end
          end
        end

        # Whether any text is a value of node, as a string.
        def text?(node)
          case node
          when Json::Union then node.nodes.any? { |option| text?(option) }
          when Json::Anything then true
          else node.equal?(Json::TYPES['string'])
          end
        end
      end

      # definition: the tool as the request declares it; index: its place.
      def self.tool(definition, index)
        function = definition['function']
        strict = function['strict'] == true
        field = "tools[#{index}].function.parameters"
        schema = function.fetch('parameters', nil) || {}
        # Without strict, nobody asked for more than the shape of the call.
        # Undeclared parameters come only where the schema says so.
        schema = strict ? {'additionalProperties' => false}.merge(schema) : loose(schema)
        record = Schema.compile({'type' => 'object'}.merge(schema), field)
        unless record.is_a?(Json::Record)
          raise RequestError.new('invalid schema: function parameters must be an object', param: field)
        end
        if (name = record.properties.keys.find { |key| key.empty? || key.match?(/[<>\r\n]/) })
          raise RequestError.new("invalid parameter name #{name.inspect}", param: field)
        end
        Tool.new(function['name'], record, strict)
      end

      def self.loose(schema)
        properties = schema['properties'].is_a?(Hash) ? schema['properties'] : {}
        properties = properties.to_h do |name, property|
          # The types that Chat#fits? checks the reply by.
          types = Chat.types(property) & Json::TYPES.keys
          [name, types.empty? ? {} : {'type' => types}]
        end
        required = Array(schema['required']).grep(String) & properties.keys
        others = schema['additionalProperties'] || properties.empty?
        {'properties' => properties, 'required' => required, 'additionalProperties' => !!others}
      end
      private_class_method :loose

      # The Acceptor of a call of one of these tools (Tool).
      def self.acceptor(tools)
        named = tools.map { |tool| Named.new(Literal.of("#{tool.name}>"), Parameters.new(Grammar.new(tool), 0)) }
        Acceptor.of(Json::BLANK, Literal.of('<function='), Choice.new(named), Json::BLANK)
      end

      # A tool's name and what follows it.
      Named = Struct.new(:name, :parameters) do
        def terminal? = false
        def expand(rest) = yield(Cell.chain([name, Json::BLANK, parameters], rest))
      end
    end
  end
end
