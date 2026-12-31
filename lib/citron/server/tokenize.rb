require 'json'
require_relative '../errors'

module Citron
  class Server
    features << 'tokenize'

    # Text to tokens and back, as llama-server has it. None of it waits for a
    # slot or touches a GPU.
    module Tokenize
      private

      # POST /tokenize {"content": TEXT}: its tokens. add_special: with those
      # that open a prompt; parse_special (true): the text of a special token is
      # that token; with_pieces: each token with its text.
      def tokenize(req, res)
        data = posted(req, res) or return
        content = text_field(data, 'content')
        special, parse, pieces = {'add_special' => false, 'parse_special' => true, 'with_pieces' => false}.map do |name, default|
          value = data.fetch(name, default)
          raise RequestError.new("#{name} must be boolean", param: name) unless [true, false].include?(value)
          value
        end
        ids = content.empty? && !special ? [] : Vocab.tokens(@vocab, content, parse, special)
        res.body = JSON.generate(tokens: pieces ? ids.map { |id| {id: id, piece: piece(id)} } : ids)
      end

      # POST /detokenize {"tokens": [ID, ...]}: their text.
      def detokenize(req, res)
        data = posted(req, res) or return
        ids = data['tokens']
        raise RequestError.new('tokens must be an array of integers', param: 'tokens') unless ids.is_a?(Array) && ids.all?(Integer)
        text = begin
          ids.map { |id| Vocab.piece(@vocab, id).b }.join
        rescue RangeError => e
          raise RequestError.new(e.message, param: 'tokens')
        end
        res.body = JSON.generate(content: text.force_encoding(Encoding::UTF_8).scrub)
      end

      # POST /apply-template: the prompt that a chat request becomes. It takes
      # the messages, tools, tool_choice, effort and response_format of one.
      def apply_template(req, res)
        data = posted(req, res) or return
        data = data.compact
        effort, header_effort = efforts(data, data['prompt_cache_key'])
        chat = Chat.new(data['messages'], data.fetch('tools', []), data.fetch('tool_choice', 'auto'), keep_tools: stable_header?)
        format = data['response_format']
        chat.answer_schema = Guided::Request.schema(format) if @guided_output && format.is_a?(Hash)
        prompt = chat.prompt(Sampling.new(reasoning: effort, header_effort: header_effort))
        # Without the marks that set the messages' text apart.
        res.body = JSON.generate(prompt: prompt.b.delete(Chat::OPEN + Chat::CLOSE).force_encoding(Encoding::UTF_8))
      end

      def posted(req, res)
        return json_body(req, res) if req.request_method == 'POST'
        error(res, 405, 'Use POST')
        nil
      end

      def text_field(data, name)
        raise RequestError.new("#{name} must be a string", param: name) unless data[name].is_a?(String)
        data[name]
      end

      # A token's text, or its bytes where it is a part of a character.
      def piece(id)
        text = Vocab.piece(@vocab, id).dup.force_encoding(Encoding::UTF_8)
        text.valid_encoding? ? text : text.bytes
      end
    end
  end
end
