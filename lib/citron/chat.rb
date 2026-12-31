require 'base64'
require 'json'
require 'securerandom'
require_relative 'sampling'

module Citron
  # Text turns, images and function calls in the Qwen4 GGUF chat template.
  class Chat
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'

    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze
    # Stands for the tokens of an earlier reply (Server::ReplyMemory::Kept).
    REPLY = "\xFD".b.freeze
    attr_reader :tools

    # The request's messages (to name the one a cache miss is about).
    attr_reader :messages

    # The bytes of each image in the last prompt, in order of appearance.
    attr_reader :images

    # The earlier replies in the last prompt that stand in it as tokens, for
    # Chat.tokens.
    attr_reader :kept

    # The function a request names in tool_choice, or nil.
    attr_reader :forced_function

    # With guided output: the tools as Guided::ToolCall::Tool, by name. Values
    # of those that say strict are read by their whole schema.
    attr_writer :guided_tools

    # With guided output: the JSON Schema of the answer (Guided::Request.schema),
    # or nil. A model that is held to names it never saw reaches for others,
    # so #prompt ends with the schema. At the end, because that leaves what the
    # cache holds of the conversation in place.
    attr_writer :answer_schema

    # choice: tool_choice, auto, none, required, or a named function
    # ({"type": "function", "function": {"name": ...}}). keep_tools: with
    # none, keep the tool list in the prompt's first message (so that the
    # conversation's cached prefix holds) and only refuse calls (see
    # #callable?); otherwise none leaves the tools out as before.
    def initialize(messages, tools, choice, keep_tools: false)
      raise RequestError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise RequestError, 'tools must be an array' unless tools.is_a?(Array)
      if choice.is_a?(Hash)
        name = choice['function'].is_a?(Hash) ? choice['function']['name'] : choice['name']
        raise RequestError, 'tool_choice must name a function' unless choice['type'] == 'function' && identifier?(name)
        @forced_function = name
        choice = 'required'
      end
      raise RequestError, 'tool_choice must be auto, none, required or a named function' unless %w[auto none required].include?(choice)
      raise RequestError, "tool_choice #{choice} needs tools" if choice == 'required' && tools.empty?
      @messages = messages
      @choice = choice
      @tools = choice == 'none' && !keep_tools ? [] : tools
      @required = {}
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise RequestError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f.fetch('parameters', {})
        raise RequestError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties',{}).is_a?(Hash)
        @required[f['name']] = Array(params['required']).grep(String)
        [f['name'],params.fetch('properties',{})]
      end
      raise RequestError, "tool_choice names an unknown function #{@forced_function}" if @forced_function && !@schemas.key?(@forced_function)
    end

    # Whether the reply may call a tool.
    def callable? = @choice != 'none' && !@tools.empty?

    # Whether the reply must open with a tool call (required or named).
    def call_required? = @choice == 'required'

    # Whether a tool asks for arguments that follow its schema.
    def strict? = @tools.any? { |tool| tool.dig('function', 'strict') == true }

    def prompt(sampling)
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @tools.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @tools.each { |tool| header << "#{plain(json(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      @images, @kept = [], []
      start = nil
      turns = @messages.each_with_index.map do |msg, index|
        raise RequestError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise RequestError, 'expected a text or image content part' unless part.is_a?(Hash) && %w[text image_url].include?(part['type'])
            next plain(part['text']) if part['type'] == 'text'
            @images << image_bytes(part['image_url'])
            IMAGE
          end.join
        end
        content = '' if content.nil? && role == 'assistant'
        # A symbol as well (see Server::Messages.to_chat): the reply goes on
        # from here.
        next start = plain(checked(content).strip) if msg[:start]
        unless msg['content'].is_a?(Array)
          checked(content)
          content = plain(role == 'assistant' ? content.strip : content)
        end
        # A symbol, which no request can hold: the reply as it was generated.
        if role == 'assistant' && (kept = msg[:kept])
          @kept << kept
          content = "<think>#{'</think>' if kept.answer}".b + REPLY
        elsif role == 'assistant'
          content = "<think>#{plain(checked(msg['reasoning_content'] || '').strip)}</think>#{content}"
          calls = msg['tool_calls'] || []
          raise RequestError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each_with_index { |call, i| content << render_call(call, "messages[#{index}].tool_calls[#{i}]") }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      turns.pop if start
      sampling.format_prompt(header + "<|im_end|>\n" + turns.join + answer_format) + start.to_s
    end

    # The tokens of a prompt rendered by #prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole. kept: what each REPLY stands for.
    def self.tokens(vocab, specials, marked, kept = [])
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise RequestError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      # Ranges of text, and between them tokens or replies.
      pieces = [[0, text.bytesize]]
      kept.each do |reply|
        from, to = pieces.pop
        at = text.index(REPLY, from)
        pieces.push([from, at], reply, [at + 1, to])
      end
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] unless piece.is_a?(Array)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      head, tail = ids.first(cut), ids.drop(cut + bare.size)
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        next piece.ids unless piece.is_a?(Array)
        Vocab.tokens(vocab, text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8), false, false)
      end + tail
    end

    # The JSON types that a parameter's schema names, in type or in the
    # branches of anyOf or oneOf. A branch that names none (a $ref, an enum)
    # may be a string as well as anything else. Empty where nothing is said.
    def self.types(schema)
      return [] unless schema.is_a?(Hash)
      return Array(schema['type']) if schema['type'] || !union?(schema)
      union(schema).flat_map { |branch| types(branch).then { |named| named.empty? ? ['string'] : named } }.uniq
    end

    def self.union(schema) = schema['anyOf'] || schema['oneOf']
    def self.union?(schema) = schema.is_a?(Hash) && !schema['type'] && union(schema).is_a?(Array) && !union(schema).empty?

    # How a call is read when it is not as the template has it:
    #   off      not at all; it stays text
    #   safe     a reply that ends after </function> without </tool_call> made
    #            its call
    #   lenient  also without </function> once every parameter is closed, and
    #            as JSON: {"name": ..., "arguments": {...}} of a declared tool
    RECOVERY = %w[off safe lenient].freeze

    # Read text, the inside of a <tool_call>; closed: whether </tool_call>
    # followed or the reply just ended. Returns the call, nil if it is none,
    # and what became of it (Server::Reply::CALLS).
    def read_call(text, closed: true, recovery: 'safe')
      call = parse_call(text) if closed || recovery != 'off'
      return [call, closed ? (fits?(call) ? 'parsed' : 'schema_invalid') : 'recovered'] if call
      call = recover_call(text) if recovery == 'lenient'
      return [call, 'recovered'] if call
      name = text[/\A\s*<function=([^>\n]+)>/, 1]
      [nil, name && !@schemas.key?(name) ? 'schema_invalid' : 'unparsed']
    end

    # Whether a parsed call has the tool's required parameters and values of
    # the declared types.
    def fits?(call)
      name, args = call[:function].values_at(:name, :arguments)
      args = JSON.parse(args)
      tool = @guided_tools&.[](name)
      return tool.valid?(args) if tool&.strict
      @required[name].all? { |key| args.key?(key) } && args.all? do |key, value|
        types = types(@schemas[name][key])
        types.empty? || json_type?(value, types)
      end
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      strict = @guided_tools&.[](match[1])&.then { |tool| tool if tool.strict }
      args = {}
      rest = match[2]
      until rest.empty?
        # A value may itself mention </parameter>: only one that ends the
        # call or leads to the next parameter closes it.
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>(?=\s*(?:<parameter=|\z))\s*/m.match(rest)
        return unless param
        key, val = param.captures
        if strict
          args[key] = strict.value(key, val)
          rest = param.post_match
          next
        end
        schema = properties[key]
        types = types(schema)
        if types.include?('string') && (union?(schema) || (types - %w[string null]).empty?)
          val = nil if val == 'null' && types.include?('null')
        elsif !types.empty?
          # Where a string is allowed too, only a listed type replaces it.
          parsed = typed(val)
          val = parsed if !types.include?('string') || json_type?(parsed, types)
        end
        args[key] = val
        rest = param.post_match
      end
      function_call(match[1], args)
    end

    private

    # The turn that asks for the answer's format.
    def answer_format
      return '' if !@answer_schema || call_required?
      free = @answer_schema == {'type' => 'object'}
      lead = callable? ? 'If you call no function, answer with one JSON' : 'Answer with one JSON'
      text = free ? "#{lead} object and nothing else." : "#{lead} value that follows this JSON Schema, and nothing else:\n#{plain(json(@answer_schema))}"
      "<|im_start|>system\n#{text}<|im_end|>\n"
    end

    def function_call(name, args)
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: name, arguments: JSON.generate(args)}}
    end

    # The lenient forms of #read_call. A call with required parameters missing
    # was more likely cut off than finished.
    def recover_call(text)
      call = parse_call("#{text}\n</function>")
      call ||= begin
        name, args = JSON.parse(text).then { |form| form.values_at('name', 'arguments') if form.is_a?(Hash) }
        args = JSON.parse(args) if args.is_a?(String)
        function_call(name, args) if @schemas.key?(name) && args.is_a?(Hash)
      end
      call if call && (@required[call.dig(:function, :name)] - JSON.parse(call.dig(:function, :arguments)).keys).empty?
    rescue JSON::ParserError, JSON::GeneratorError
      nil
    end

    def types(schema) = Chat.types(schema)
    def union?(schema) = Chat.union?(schema)

    # val as the JSON value it spells, or val itself when it spells none or
    # one that cannot be written back (1e999 reads as Infinity).
    def typed(val)
      parsed = JSON.parse(val)
      JSON.generate([[parsed]])
      parsed
    rescue JSON::ParserError, JSON::GeneratorError
      val
    end

    def json_type?(value, types)
      names = case value
              when Integer then %w[integer number]
              when Float then %w[number]
              when true, false then %w[boolean]
              when Array then %w[array]
              when Hash then %w[object]
              when nil then %w[null]
              else %w[string]
              end
      !(names & types).empty?
    end

    # JSON of a part of the request.
    def json(value)
      JSON.generate(value)
    rescue JSON::GeneratorError, JSON::NestingError
      raise RequestError, 'the request holds invalid text or a number out of range'
    end

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise RequestError, 'expected text message content' unless text.is_a?(String)
      text
    end

    # Text from a message, marked for Chat.tokens.
    def plain(text)
      text = checked(text).dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : OPEN + text.b + CLOSE
    end

    # Images arrive inline as data URLs: the server fetches nothing.
    def image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url.to_s)
      raise RequestError, 'expected an image as a base64 data URL' unless match
      Base64.decode64(match[1])
    end

    # where: the call's place in the request, for the error.
    def render_call(call, where)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise RequestError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = {} if args.nil? || (args.is_a?(String) && args.strip.empty?)
      begin
        args = JSON.parse(args) if args.is_a?(String)
      rescue JSON::ParserError
        raise RequestError.new("#{where}.function.arguments is not valid JSON", param: "#{where}.function.arguments")
      end
      raise RequestError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise RequestError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : json(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
