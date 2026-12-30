require_relative '../errors'
require_relative '../guided/request'
require_relative '../sampling'
require_relative 'priority'
require_relative 'reply_memory'

module Citron
  class Server
    # What the mappers of other APIs to /v1/chat/completions share.
    module Foreign
      # Fields that mean the same everywhere, and citron's own.
      FIELDS = %w[stream temperature top_p top_k min_p presence_penalty repetition_penalty reasoning_temperature seed loop_passes
                  prompt_cache_key cache_prompt citron service_tier parallel_tool_calls].freeze
      # Efforts that other APIs have beyond those of Sampling.
      EFFORTS = {'max' => 'xhigh'}.freeze
      STRICT = Guided::Compiled.new
      private_constant :STRICT

      module_function

      def common(data) = data.slice(*FIELDS)

      # How urgent a request is by what the client's own headers say of it,
      # unless the request says so in words that are meant for it. Only with
      # --client-priority-hints.
      def hint(chat, priority, headers)
        own = chat.fetch('citron', {})
        chat['citron'] = {**own, 'priority' => priority} if own.is_a?(Hash) && !Priority.asked(chat, headers, hints: true)
      end

      # Reason with that effort, or if there is none that is known, with the
      # server's own.
      def effort(chat, effort)
        effort = EFFORTS.fetch(effort, effort)
        if Sampling::EFFORTS.include?(effort) || Sampling::EFFORT_ALIASES.key?(effort)
          chat['reasoning_effort'] = effort
        else
          chat['chat_template_kwargs'] = {'enable_thinking' => true}
        end
      end

      # strict: hold its calls to the schema, if that can be done. Refusing the
      # request over a keyword would leave these clients without any tool.
      def tool(name, description, parameters, strict)
        # Some MCP servers say null for what they leave out.
        parameters = parameters.compact if parameters.is_a?(Hash)
        function = {'name' => name, 'description' => description, 'parameters' => parameters}.compact
        tool = {'type' => 'function', 'function' => function}
        function['strict'] = true if strict && compiles?({'type' => 'function', 'function' => function.merge('strict' => true)})
        tool
      end

      def compiles?(tool)
        !!STRICT.fetch(tool, 'tools') { Guided::ToolCall.tool(tool, 0) }
      rescue RequestError
        false
      end
    end
  end
end
