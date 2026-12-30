require_relative '../errors'
require_relative 'encoders/responses'
require_relative 'foreign'
require_relative 'transcript'

module Citron
  class Server
    features << 'responses'

    # POST /v1/responses, for clients of OpenAI's API such as Codex, which
    # sends the whole conversation each time. The server stores none. What is
    # not known here is ignored, but for what would change what the reply
    # means.
    module Responses
      # What a tool of a request is called in the prompt, and what the client
      # calls it. custom: it takes text instead of arguments.
      Name = Struct.new(:name, :namespace, :custom)
      # The namespace of tools that have none.
      DEFAULT_NAMESPACE = 'functions'.freeze
      # The only parameter of a custom tool.
      INPUT = 'input'.freeze
      # Codes by which clients know that they should come back later.
      OVERLOADED = %w[queue_full loop_busy unavailable].freeze

      # The request as one for /v1/chat/completions, and the Name of each tool
      # by its name there. hints: whether headers say how urgent it is.
      def self.to_chat(data, headers, memory: nil, images: false, guided: false, hints: false)
        data = data.compact
        refuse(data)
        chat = Foreign.common(data)
        chat['prompt_cache_key'] ||= headers['thread-id'] || headers['session-id']
        Foreign.hint(chat, 'low', headers) if hints && headers['x-openai-subagent']
        transcript = Transcript.new(memory: memory, images: images)
        transcript.turn('system', data['instructions']) if data['instructions'].is_a?(String) && !data['instructions'].empty?
        input = data['input']
        input = [{'role' => 'user', 'content' => input}] if input.is_a?(String)
        raise RequestError.new('input must be a string or a nonempty array', param: 'input') unless input.is_a?(Array) && !input.empty?
        input.each { |item| item(transcript, item) if item.is_a?(Hash) }
        chat['messages'] = transcript.messages
        # Tools may also come as items of the conversation.
        listed = Array(data['tools']) + input.flat_map { |item| item.is_a?(Hash) && item['type'] == 'additional_tools' ? Array(item['tools']) : [] }
        names, tools = {}, {}
        listed.each do |tool|
          tools(tool, guided) do |name, made|
            flat = made['function']['name']
            names[flat], tools[flat] = name, made
          end
        end
        chat['tools'] = tools.values
        choice(chat, data['tool_choice'])
        chat['max_tokens'] = data['max_output_tokens']
        Foreign.effort(chat, data['reasoning']['effort']) if data['reasoning'].is_a?(Hash) && data['reasoning']['effort']
        format(chat, data['text'], guided)
        [chat.compact, names]
      end

      # The error object of a reply, from the one Http#error makes.
      def self.envelope(error)
        OVERLOADED.include?(error['code']) ? error.merge('code' => 'server_is_overloaded') : error
      end

      class << self
        # Add an item of the conversation to transcript.
        def item(transcript, item)
          case item['type']
          when 'message', nil then message(transcript, item)
          when 'reasoning' then transcript.reasoning(reasoning(item))
          when 'function_call' then transcript.call(item['call_id'], flat(item['namespace'], item['name']), item['arguments'])
          when 'custom_tool_call' then transcript.call(item['call_id'], flat(item['namespace'], item['name']), {INPUT => item['input'].to_s})
          when 'function_call_output', 'custom_tool_call_output' then transcript.result(item['call_id'], output(transcript, item['output']))
          # From another agent.
          when 'agent_message' then transcript.turn('user', parts(transcript, item['content']))
          end
        end

        def flat(namespace, name)
          return name.to_s if [nil, '', DEFAULT_NAMESPACE].include?(namespace)
          "#{namespace}#{'__' unless namespace.end_with?('_', '.', '/')}#{name}"
        end

        private

        def refuse(data)
          field = %w[previous_response_id conversation background].find { |name| data[name] }
          return unless field
          raise RequestError.new("#{field} is unsupported: this server stores no responses; send the whole conversation as input",
                                 code: 'unsupported_parameter', param: field)
        end

        def message(transcript, item)
          case item['role']
          when 'user' then transcript.turn('user', parts(transcript, item['content']))
          when 'system', 'developer' then transcript.turn('system', parts(transcript, item['content']))
          when 'assistant'
            content = item['content']
            transcript.say(content.is_a?(String) ? content : Array(content).grep(Hash).map { |part| (part['text'] || part['refusal']).to_s }.join)
          end
        end

        # Ours comes back in encrypted_content; what another server put there
        # cannot be read.
        def reasoning(item)
          ours = Encoders::Responses.unseal(item['encrypted_content'])
          return ours if ours
          Array(item['content']).grep(Hash).map { |part| part['text'].to_s }.join
        end

        def output(transcript, output)
          case output
          when String then output
          when Array then parts(transcript, output)
          when nil then ''
          else JSON.generate(output)
          end
        end

        def parts(transcript, content)
          return content if content.is_a?(String)
          Array(content).grep(Hash).filter_map do |part|
            case part['type']
            when 'input_text', 'output_text', 'text' then transcript.text(part['text'])
            when 'input_image'
              url = part['image_url']
              transcript.image(url.is_a?(Hash) ? url['url'] : url)
            when 'input_file', 'input_audio' then transcript.text('[A file was here, but this server reads only text and images.]')
            end
          end
        end

        # Tools that the client runs. Those that OpenAI's servers would run,
        # such as web_search, are left out: Codex offers them unasked.
        def tools(tool, guided, namespace = nil, &block)
          return unless tool.is_a?(Hash)
          name = tool['name']
          case tool['type']
          when 'function'
            yield Name.new(name, namespace, false), Foreign.tool(flat(namespace, name), tool['description'], tool['parameters'] || {}, guided && tool['strict'] == true)
          when 'custom'
            yield Name.new(name, namespace, true), Foreign.tool(flat(namespace, name), describe(tool), {
              'type' => 'object', 'properties' => {INPUT => {'type' => 'string'}}, 'required' => [INPUT]
            }, false)
          when 'namespace' then Array(tool['tools']).each { |member| tools(member, guided, name, &block) }
          end
        end

        # The format of a custom tool's text, as far as words can hold it.
        def describe(tool)
          format = tool['format']
          text = "#{tool['description']}\n\nGive its whole input as text in the parameter #{INPUT}, not as JSON."
          return text.strip unless format.is_a?(Hash) && format['definition'].is_a?(String)
          "#{text} It has to follow this #{format['syntax']} grammar:\n#{format['definition']}".strip
        end

        def choice(chat, choice)
          case choice
          when 'auto', 'none', 'required' then chat['tool_choice'] = choice
          when Hash
            case choice['type']
            when 'function', 'custom'
              chat['tool_choice'] = {'type' => 'function', 'function' => {'name' => flat(choice['namespace'], choice['name'])}}
            when 'allowed_tools' then chat['tool_choice'] = 'required' if choice['mode'] == 'required'
            end
          end
        end

        def format(chat, text, guided)
          format = text['format'] if text.is_a?(Hash)
          return if !format.is_a?(Hash) || format['type'] == 'text'
          unless guided
            raise RequestError.new('text.format: only text output is supported (start the server with --guided-output)',
                                   code: 'unsupported_parameter', param: 'text.format')
          end
          chat['response_format'] = {'type' => format['type'], 'json_schema' => format.slice('name', 'schema', 'strict')}
        end
      end

      private

      def responses(req, res, data, call)
        chat, names = Responses.to_chat(data, req, memory: replies, images: !!@images, guided: @guided_output, hints: @client_priority_hints)
        chat['return_progress'] = true
        serve(req, res, chat, call, Encoders::Responses.new(@name, names, memory: replies), {'response_format' => 'text.format'})
      end
    end
  end
end
