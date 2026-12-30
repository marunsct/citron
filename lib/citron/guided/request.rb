require_relative 'guide'

module Citron
  module Guided
    # The formats that one chat request asks for: a JSON answer, calls of its
    # tools, or either.
    class Request
      ACCEPTORS = Compiled.new
      private_constant :ACCEPTORS

      attr_reader :plan, :schema

      # The JSON Schema that response_format asks the answer to follow, or nil.
      def self.schema(format)
        return if format.nil? || format['type'] == 'text'
        return {'type' => 'object'} if format['type'] == 'json_object'
        wanted = format['json_schema']
        schema = wanted['schema'] if wanted.is_a?(Hash)
        return schema if schema.is_a?(Hash)
        raise RequestError.new('response_format json_schema needs a schema', param: 'response_format')
      end

      # format: response_format. conversation: the request's Chat, whose calls
      # are guided if they are required or a tool says strict; with a format,
      # whenever calls are allowed. nil if nothing is to be guided. The rest:
      # see Plan.
      def self.build(format, conversation, **rest)
        schema = self.schema(format)
        calls = conversation.callable? && (schema || conversation.call_required? || conversation.strict?)
        new(schema, calls ? conversation : nil, rest) if schema || calls
      end

      def initialize(schema, conversation, rest)
        @schema = Schema.compile(schema, 'response_format') if schema
        @required = !!conversation&.call_required?
        if conversation
          tools = conversation.tools
          # The compiled tools do not change with a request; what the grammar
          # learned about tokens is worth keeping too.
          acceptor, conversation.guided_tools = ACCEPTORS.fetch([tools, conversation.forced_function], 'tools') do
            made = tools.each_with_index.map { |tool, i| ToolCall.tool(tool, i) }
            offered = conversation.forced_function ? made.select { |tool| tool.name == conversation.forced_function } : made
            [ToolCall.acceptor(offered), made.to_h { |tool| [tool.name, tool] }]
          end
        end
        answer = Acceptor.of(Json::BLANK, @schema, Json::BLANK) if @schema
        @plan = Plan.new(answer: answer, call: acceptor, report: Report.new, **rest)
      end

      def guide = Guide.start(@plan)

      # Whether an answer has to follow the reasoning: a JSON answer, or a
      # call that was required.
      def answer_needed? = !!@schema || @required

      def report = @plan.report

      # Whether the finished reply keeps the format. text: its content; calls:
      # how many it made; broken: whether one of them did not parse or fit.
      def valid?(text, calls, broken)
        return false if report.failed || report.relaxed? || broken
        return true if calls.positive?
        return !@required unless @schema
        @schema.valid?(JSON.parse(text))
      rescue JSON::ParserError
        false
      end
    end
  end
end
