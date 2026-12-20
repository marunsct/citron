require 'json'
require_relative 'chat'

module Citron
  # Muse Glimmer's chat format (llama.cpp models/templates/muse-glimmer.jinja):
  #
  #   <|start|>system<|message|>...<|eot|><|start|>user<|message|>...<|eot|>
  #   <|start|>assistant to=self<|message|>reasoning<|eom|>
  #   <|start|>assistant to=user<|message|>reply<|eot|>
  #
  # with tool calls as <|start|>assistant to=NAME<|message|><atem:function_calls>
  # blocks and tool results as <|start|>tool NAME<|message|><tool_output ...>.
  # Message text is marked as Chat marks it, so Chat.tokens never reads
  # delimiters out of it.
  class MuseChat
    DEFAULT_SYSTEM = 'You are a helpful AI assistant.'
    KNOWLEDGE_CUTOFF = '2026-01-04'
    STRENGTHS = %w[low medium high xhigh].freeze

    attr_reader :tools

    def initialize(messages, tools = [], reasoning: 'high', date: Time.now.utc.strftime('%Y-%m-%d'))
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      raise ArgumentError, "reasoning must be one of #{STRENGTHS.join(', ')}" unless STRENGTHS.include?(reasoning)
      @messages, @tools, @reasoning, @date = messages, tools, reasoning, date
      @tools.each do |tool|
        f = function(tool)
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && f['name'].is_a?(String) && !f['name'].empty?
      end
    end

    # The marked prompt, ending with the generation prompt <|start|>assistant.
    def prompt
      out = +''.b
      unless @messages.any? { |m| m.is_a?(Hash) && m['role'] == 'system' }
        out << "<|start|>system<|message|>#{DEFAULT_SYSTEM}\nKnowledge cutoff: #{KNOWLEDGE_CUTOFF}."
        out << "\nCurrent date: #{@date}." if @date
        out << "\n\n" << reasoning_line << tool_block << "\n\n" << recipients << '<|eot|>'
      end
      @messages.each_with_index do |m, i|
        raise ArgumentError, 'invalid chat message' unless m.is_a?(Hash) && %w[system developer user assistant tool].include?(m['role'])
        role = m['role'] == 'developer' ? 'system' : m['role']
        following = @messages[i+1]
        same_next = following.is_a?(Hash) && following['role'] == m['role']
        case role
        when 'system'
          text = content(m['content']).gsub(/reasoning effort/i) { |s| s.sub(/effort/i) { |e| e == 'EFFORT' ? 'STRENGTH' : e[0] == 'E' ? 'Strength' : 'strength' } }
          out << '<|start|>system<|message|>' << plain(text)
          out << "\n\n" << reasoning_line unless text.downcase.include?('reasoning strength')
          out << tool_block << "\n\n" << recipients << '<|eot|>'
        when 'user'
          out << '<|start|>user<|message|>' << plain(content(m['content'])) << '<|eot|>'
        when 'tool'
          name = m['name'] || tool_name(m['tool_call_id']) || ''
          out << "<|start|>tool #{plain(name)}<|message|><tool_output name=\"" << plain(name) << "\">\n"
          out << plain(content(m['content'])) << "\n</tool_output><|eot|>"
        when 'assistant'
          reasoning = m['reasoning_content']
          out << '<|start|>assistant to=self<|message|>' << plain(reasoning) << '<|eom|>' if reasoning.is_a?(String) && !reasoning.empty?
          calls = m['tool_calls']
          if calls.is_a?(Array) && !calls.empty?
            calls.each_with_index do |call, j|
              f = call.is_a?(Hash) && call['function']
              raise ArgumentError, 'invalid tool call' unless f.is_a?(Hash) && f['name'].is_a?(String)
              out << "<|start|>assistant to=#{plain(f['name'])}<|message|>" << atem(f)
              out << (j == calls.size - 1 ? (same_next ? '<|eom|>' : '<|eot|>') : '<|eom|>')
            end
          else
            out << '<|start|>assistant to=user<|message|>' << plain(content(m['content'])) << '<|eot|>'
          end
        end
      end
      out << '<|start|>assistant'
    end

    def tokens(vocab, specials) = Chat.tokens(vocab, specials, prompt)

    # The declared function a called name means. The recipient list offers
    # "get_weather.*" for a function without a namespace, and Muse may call
    # it as get_weather.get_weather.
    def function_name(name)
      names = @tools.map { |t| function(t)['name'] }
      return name if names.include?(name)
      namespace, rest = name.split('.', 2)
      [rest, namespace].find { |candidate| candidate && names.include?(candidate) } || name
    end

    # The reply text after the generation prompt, read as llama.cpp's
    # muse-glimmer parser reads it: reasoning (to=self), then a reply to the
    # user or tool calls. Works on partial text too.
    def self.parse(text)
      reasoning = +''
      content = +''
      calls = []
      text.split('<|start|>assistant').each do |segment|
        head, body = segment.split('<|message|>', 2)
        next unless body
        body = body.sub(/<\|(?:eom|eot)\|>.*\z/m, '')
        recipient = head[/\A\s*to=(\S+)/, 1] || 'user'
        if recipient == 'self'
          reasoning << body
        elsif recipient == 'user'
          content << body
        else
          calls << parse_call(recipient, body)
        end
      end
      { reasoning: reasoning, content: content, tool_calls: calls.compact }
    end

    def self.parse_call(name, body)
      invoke = body[/<atem:invoke name="([^"]*)">/, 1] || name
      args = {}
      body.scan(%r{<atem:parameter name="([^"]*)">(.*?)</atem:parameter>}m) do |key, value|
        args[key] = begin
          parsed = JSON.parse(value)
          parsed.is_a?(String) ? value : parsed
        rescue JSON::ParserError
          value
        end
      end
      { 'name' => invoke, 'arguments' => args, 'complete' => body.include?('</atem:function_calls>') }
    end

    private

    def function(tool) = tool.is_a?(Hash) && tool['type'] == 'function' ? tool['function'] : tool

    def reasoning_line = "Reasoning strength: #{@reasoning}."

    def recipients
      namespaces = @tools.map { |t| function(t)['name'].split('.').first }.uniq
      "# Valid recipients: #{(['"self"'] + namespaces.map { |n| %("#{plain(n)}.*") } + ['"user"']).join(', ')}."
    end

    def tool_block
      return ''.b if @tools.empty?
      fns = @tools.map { |t| function(t) }
      namespaces = fns.map { |f| f['name'].split('.').first }.uniq
      out = +"\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n".b
      out << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      out << "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      out << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
      out << "Here are the functions available in JSONSchema format:\n// Tool metadata\n"
      namespaces.each { |n| out << plain(%({"name": #{tojson(n)}, "description": ""}\n)) }
      out << '// Function schemas'
      fns.each do |f|
        out << "\n" << plain(%({"name": #{tojson(f['name'])}, "description": #{tojson(f['description'])}, "parameters": #{tojson(f['parameters'])}}))
      end
      out << "\n\nHere's an example of how to call a function in the tool set:\n"
      out << "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
      out << "to=example_tool_name.example_function_name\n\n"
      out << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n"
      out << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      out << "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
      out << "</atem:invoke>\n</atem:function_calls>"
    end

    def atem(f)
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'tool call arguments must be an object' unless args.is_a?(Hash)
      out = +"<atem:function_calls>\n<atem:invoke name=\"".b << plain(f['name']) << "\">\n"
      args.each do |k, v|
        value = case v
                when true, false, nil then v.nil? ? 'null' : v.to_s
                when Hash, Array then tojson(v)
                else v.to_s
                end
        out << '<atem:parameter name="' << plain(k.to_s) << '">' << plain(value) << "</atem:parameter>\n"
      end
      out << "</atem:invoke>\n</atem:function_calls>"
    end

    # JSON as the template's tojson writes it (Python's json.dumps).
    def tojson(value)
      case value
      when Hash then '{' + value.map { |k, v| "#{JSON.generate(k.to_s)}: #{tojson(v)}" }.join(', ') + '}'
      when Array then '[' + value.map { |v| tojson(v) }.join(', ') + ']'
      else JSON.generate(value)
      end
    end

    def tool_name(id)
      return unless id
      @messages.each do |m|
        next unless m.is_a?(Hash) && m['tool_calls'].is_a?(Array)
        m['tool_calls'].each { |c| return c.dig('function', 'name') if c.is_a?(Hash) && c['id'] == id }
      end
      nil
    end

    def content(value)
      case value
      when String then value
      when nil then ''
      when Array
        value.map do |part|
          raise ArgumentError, 'expected text content parts' unless part.is_a?(Hash) && part['type'] == 'text' && part['text'].is_a?(String)
          part['text']
        end.join
      else raise ArgumentError, 'invalid message content'
      end
    end

    def plain(text)
      text = text.to_s.dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : Chat::OPEN + text.b + Chat::CLOSE
    end
  end
end
