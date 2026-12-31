require_relative 'chat_completions'

module Citron
  class Server
    module Encoders
      # POST /v1/completions: bare text instead of a message.
      class Completions < ChatCompletions
        private

        def object = 'text_completion'
        def open_stream = nil
        def choice(_kind = nil, value = nil) = {text: value || ''}
        def whole = {text: @message[:content]}
      end
    end
  end
end
