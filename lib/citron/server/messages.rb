require 'base64'
require_relative '../errors'
require_relative 'encoders/messages'
require_relative 'foreign'
require_relative 'transcript'

module Citron
  class Server
    features << 'messages'

    # POST /v1/messages and /v1/messages/count_tokens, for clients of
    # Anthropic's API such as Claude Code. Its fields are open lists to such
    # clients: what is not known here is ignored, never refused.
    module Messages
      ERRORS = {400 => 'invalid_request_error', 401 => 'authentication_error', 403 => 'permission_error', 404 => 'not_found_error',
                413 => 'request_too_large', 429 => 'rate_limit_error', 503 => 'overloaded_error'}.freeze

      # Claude Code opens its system prompt with a line about itself:
      #
      #   x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;
      #
      # Its values differ between conversations, and in old versions between
      # requests, so nothing after it could be shared in the prompt cache.
      # Anthropic's own endpoint takes it out as well. Only the name and the
      # KEY=VALUE pairs right after it go: a client may have put its
      # instructions into the same block.
      ATTRIBUTION = /\Ax-anthropic-billing-header:(?:[ \t]*[\w-]+=[^;\s]*(?:;|(?=\s*(?:\n|\z))))+\s*/

      # What Claude Code's x-claude-code-request-class says of a request. The
      # conversation waits while it is compacted, so that is no less urgent.
      CLASSES = {'main' => 'normal', 'compaction' => 'normal', 'subagent' => 'low', 'workflow' => 'low', 'auxiliary' => 'low'}.freeze

      # A request in the form of /v1/chat/completions. headers: gives request
      # headers by name. hints: whether they say how urgent it is.
      def self.to_chat(data, headers, memory: nil, images: false, guided: false, hints: false)
        data = data.compact
        chat = Foreign.common(data)
        # No key of its own: the agent of the session it comes from.
        session = [headers['x-claude-code-session-id'], headers['x-claude-code-agent-id']].compact
        chat['prompt_cache_key'] ||= session.join(':') unless session.empty?
        urgency = CLASSES[headers['x-claude-code-request-class']] if hints
        Foreign.hint(chat, urgency, headers) if urgency
        transcript = Transcript.new(memory: memory, images: images)
        system(transcript, data['system'])
        messages = data['messages']
        raise RequestError.new('messages: expected a nonempty list', param: 'messages') unless messages.is_a?(Array) && !messages.empty?
        messages.each_with_index { |message, i| message(transcript, message, "messages.#{i}") }
        chat['messages'] = transcript.messages
        chat['tools'] = Array(data['tools']).filter_map { |tool| tool(tool, guided) }
        choice(chat, data['tool_choice'])
        chat['parallel_tool_calls'] = false if data['tool_choice'].is_a?(Hash) && data['tool_choice']['disable_parallel_tool_use'] == true
        # 0 reads the prompt into the cache and answers nothing.
        data['max_tokens'] == 0 ? chat['n_predict'] = 0 : chat['max_tokens'] = data['max_tokens']
        stops = data['stop_sequences']
        chat['stop'] = stops.grep(String).reject(&:empty?).first(4) if stops.is_a?(Array)
        output = data['output_config'].is_a?(Hash) ? data['output_config'] : {}
        effort(chat, data['thinking'], output['effort'])
        %w[output_config.format output_format].zip([output['format'], data['output_format']]) do |name, format|
          next unless format.is_a?(Hash)
          # The words by which clients know to leave the field out.
          raise RequestError.new("#{name}: Extra inputs are not permitted", code: 'unsupported_parameter', param: name) unless guided
          raise RequestError.new("#{name}.type: expected json_schema", param: name) unless format['type'] == 'json_schema'
          chat['response_format'] = {'type' => 'json_schema', 'json_schema' => {'schema' => format['schema']}}
        end
        # An assistant message at the end is the start of the reply. The API
        # has that only without thinking and without a format. With either, it
        # is a turn like any other here and not an error: an agent that cut its
        # conversation short there would send the same again and again.
        last = chat['messages'].last
        if last['role'] == 'assistant' && chat['reasoning_effort'] == 'none' && !last['tool_calls'] && !chat['response_format']
          last.delete(:kept)
          last[:start] = true
        end
        chat.compact
      end

      # The error object of a reply, from the one Http#error makes.
      def self.envelope(status, error)
        message, field = error.values_at('message', 'param')
        # There is no field for the one to blame.
        message = "#{field}: #{message}" unless field.nil? || message.include?(field)
        if error['code'] == 'context_length_exceeded'
          # Claude Code shortens the conversation and retries on these words.
          message = "Prompt is too long: #{error['prompt_tokens']} tokens > #{error['context_size']} maximum"
        end
        {type: 'error', error: {type: ERRORS.fetch(status) { status < 500 ? 'invalid_request_error' : 'api_error' }, message: message},
         request_id: error['request_id']}.compact
      end

      class << self
        # Add the blocks of a reply to transcript.
        def reply(transcript, blocks)
          transcript.reply
          blocks.each do |block|
            next unless block.is_a?(Hash)
            case block['type']
            when 'text' then transcript.say(block['text'].to_s)
            when 'thinking' then transcript.reasoning(thinking(block))
            when 'tool_use' then transcript.call(block['id'], block['name'], block['input'])
            end
          end
        end

        private

        def thinking(block)
          return block['thinking'] if block['thinking'].is_a?(String) && !block['thinking'].empty?
          Encoders::Messages.unsign(block['signature'])
        end

        def system(transcript, value)
          texts = value.is_a?(Array) ? value.map { |block| block['text'] if block.is_a?(Hash) } : [value]
          texts = texts.grep(String)
          texts[0] = texts[0].sub(ATTRIBUTION, '') if texts[0]
          texts.reject! { |text| text.strip.empty? }
          transcript.turn('system', texts.map { |text| transcript.text(text) }) unless texts.empty?
        end

        def message(transcript, message, where)
          role, content = message.values_at('role', 'content') if message.is_a?(Hash)
          raise RequestError.new("#{where}.role: expected user, assistant or system", param: "#{where}.role") unless %w[user assistant system].include?(role)
          content = [{'type' => 'text', 'text' => content}] if content.is_a?(String)
          raise RequestError.new("#{where}.content: expected a string or a list of blocks", param: "#{where}.content") unless content.is_a?(Array) || content.nil?
          content ||= []
          return reply(transcript, content) if role == 'assistant'
          parts = []
          flush = lambda do
            transcript.turn(role, parts) unless parts.empty?
            parts = []
          end
          content.each do |block|
            next unless block.is_a?(Hash)
            if block['type'] == 'tool_result'
              flush.call
              transcript.result(block['tool_use_id'], result(transcript, block))
            else
              parts.concat(parts(transcript, block))
            end
          end
          flush.call
        end

        def result(transcript, block)
          content = block['content']
          content = [{'type' => 'text', 'text' => content}] if content.is_a?(String)
          parts = Array(content).grep(Hash).flat_map { |part| parts(transcript, part) }
          return parts unless block['is_error'] && parts.all? { |part| part['type'] == 'text' && part['text'].strip.empty? }
          [transcript.text('The tool failed without saying why.')]
        end

        # A block of a user's message or a tool's result, as parts of a turn.
        def parts(transcript, block)
          case block['type']
          when 'text' then [transcript.text(block['text'])]
          when 'image' then [image(transcript, block['source'])]
          when 'document' then document(transcript, block)
          when 'search_result' then [transcript.text([block['title'], block['source']].grep(String).join(' ')), *Array(block['content']).grep(Hash).flat_map { |part| parts(transcript, part) }]
          # What a tool search found. Its definition is among the tools.
          when 'tool_reference' then [transcript.text("Found the tool #{block['tool_name']}.")]
          else []
          end
        end

        def image(transcript, source)
          return transcript.image(nil) unless source.is_a?(Hash) && source['type'] == 'base64'
          transcript.image("data:#{source['media_type']};base64,#{source['data']}")
        end

        def document(transcript, block)
          source = block['source'].is_a?(Hash) ? block['source'] : {}
          title = [transcript.text(block['title'])] if block['title'].is_a?(String)
          case source['type']
          when 'text' then [*title, transcript.text(source['data'])]
          when 'content'
            content = source['content']
            [*title, *(content.is_a?(String) ? [transcript.text(content)] : Array(content).grep(Hash).flat_map { |part| parts(transcript, part) })]
          else [*title, transcript.text('[A document was here, but this server only reads documents of plain text.]')]
          end
        end

        # A tool the client runs. The server tools of Anthropic's API have a
        # type of their own and no schema; none of them runs here.
        def tool(tool, guided)
          return unless tool.is_a?(Hash) && [nil, 'custom'].include?(tool['type']) && tool['input_schema'].is_a?(Hash)
          Foreign.tool(tool['name'], tool['description'], tool['input_schema'], guided && tool['strict'] == true)
        end

        def choice(chat, choice)
          case choice.is_a?(Hash) && choice['type']
          when 'any' then chat['tool_choice'] = 'required'
          when 'none' then chat['tool_choice'] = 'none'
          when 'tool' then chat['tool_choice'] = {'type' => 'function', 'function' => {'name' => choice['name']}}
          end
        end

        # Without thinking or an effort there is no reasoning, as in the API:
        # such requests come with small limits, for a title or a verdict.
        def effort(chat, thinking, effort)
          kind = thinking['type'] if thinking.is_a?(Hash)
          return chat['reasoning_effort'] = 'none' if kind == 'disabled' || (kind.nil? && effort.nil?)
          Foreign.effort(chat, effort)
          budget = thinking['budget_tokens'] if kind == 'enabled'
          chat['reasoning_budget_tokens'] = budget if budget.is_a?(Integer) && budget >= 0
        end
      end

      private

      def messages(req, res, data, call)
        chat = Messages.to_chat(data, req, memory: replies, images: !!@images, guided: @guided_output, hints: @client_priority_hints)
        chat['return_progress'] = true
        omit = data['thinking'].is_a?(Hash) && data['thinking']['display'] == 'omitted'
        serve(req, res, chat, call, Encoders::Messages.new(@name, memory: replies, omit: omit), {'response_format' => 'output_config.format'})
      end

      # What a request would hold, without running it. One that is too long to
      # run is counted too: clients ask to know by how much.
      def count_message_tokens(req, res)
        return error(res, 405, 'Use POST') unless req.request_method == 'POST'
        data = json_body(req, res) or return
        chat = Messages.to_chat(data, req, memory: replies, images: !!@images, guided: true)
        count = begin
          parse(chat.slice('messages', 'tools', 'tool_choice', 'prompt_cache_key', 'reasoning_effort', 'chat_template_kwargs', *('response_format' if @guided_output)), true, req).ids.size
        rescue RequestError => e
          e.details[:prompt_tokens] or raise
        end
        res.body = JSON.generate(input_tokens: count)
      end

      def replies = @replies ||= ReplyMemory.new
    end
  end
end
