module Citron
  # What broke a prompt cache hit: which message of the prompt departs from
  # the history the cache holds, why, and what that cost. It only reads
  # token lists; nothing here changes what the cache does.
  module CacheMiss
    # none:                     nothing changed: a hit, a repeat of the same
    #                           prompt, or a request that turned reuse off
    # reply_resent_differently: the prompt departs after the end of the
    #                           previous one, inside the reply: the client sent
    #                           the reply back in another form
    # earlier_text_changed:     a message of the previous prompt changed
    # system_changed, tools_changed, effort_changed: that part of it did
    # new_branch:               another conversation of the same key, which
    #                           only shares its opening (as does a prompt
    #                           rewritten from early on, such as after
    #                           the harness summed it up)
    # new_key:                  nothing was held for this key, or no key was
    #                           given and nothing opens the same way
    # evicted:                  the key's history was dropped for room, or
    #                           lost when its GPU failed
    # key_busy:                 another request was using the key
    CAUSES = %w[none reply_resent_differently earlier_text_changed system_changed tools_changed effort_changed new_branch new_key
                evicted key_busy].freeze

    # A history the cache held: common is how many of its tokens the prompt
    # starts with, prompt_end how many of them came from its last request
    # (the rest is the reply).
    History = Struct.new(:tokens, :common, :checkpoints, :prompt_end) do
      def size = tokens.size
    end

    # The cause of a divergence and the part of the prompt it lies in (see
    # Parts#at), or nil. branch: whether the prompt leaves out so much of
    # history that it may be another conversation.
    def self.divergence(ids, history, parts, branch)
      at = history.common
      return ['none', nil] if at == ids.size-1 && history.tokens[at] == ids[at]
      part = parts&.at(ids, history.tokens, at)
      return ['reply_resent_differently', part] if history.prompt_end && at >= history.prompt_end
      return ['new_branch', part] if branch && !parts&.edit?(ids, history.tokens, at)
      cause = case part && part[:role]
              when 'header' then 'effort_changed'
              when 'tools' then 'tools_changed'
              when 'system' then 'system_changed'
              else 'earlier_text_changed'
              end
      [cause, part]
    end

    # The messages of a chat prompt and where they lie among its tokens.
    # Message 0 is the template's own: the line that names the reasoning effort
    # (header) and the tool list (tools).
    class Parts
      # Tokens at the start of the next message that must agree for a
      # change to count as an edit of the same conversation.
      EDIT = 32
      # The header line is shorter than this many tokens.
      HEADER = 64

      # marker: the token that starts a message; messages: the request's;
      # text: gives the text of a few tokens.
      def initialize(marker, messages, &text)
        @marker, @messages, @text = marker, messages, text
      end

      # The message of ids that token number at belongs to: its index, of how
      # many, its role (reply for the prompt's last, open turn) and, for a
      # tool result or a call, the tool's name. old: the tokens that ids
      # departs from there.
      def at(ids, old, at)
        index = ids.first(at+1).count(@marker)-1
        part = {index: index, of: @messages.size+1}
        return part.merge(role: header?(ids, old, at) ? 'header' : 'tools') unless index.positive?
        message = @messages[index-1] or return part.merge(role: 'reply')
        role = message['role'] == 'developer' ? 'system' : message['role']
        {**part, role: role, tool: tool(message)}.compact
      end

      # Whether the message after the change is the same in both, so that one
      # conversation was edited rather than another one started.
      def edit?(ids, old, at)
        a, b = [ids, old].map { |list| following(list, at) }
        !a.nil? && a.size == EDIT && a == b
      end

      # Whether the first n tokens of ids hold a whole reply of the model's.
      # Agents that share instructions part before one; what comes after it
      # belongs to one conversation.
      def reply_within?(ids, n)
        @messages.first([ids.first(n).count(@marker)-2, 0].max).any? { |message| message['role'] == 'assistant' }
      end

      # Where the prompt's last turn, the one the model is to write, begins.
      def reply_at(ids) = ids.rindex(@marker)

      private

      def following(list, at)
        rest = list.drop(at+1)
        start = rest.index(@marker)
        start && rest[start, EDIT]
      end

      # Whether the two depart before the header line has named the effort,
      # or name another one. Tools follow the header line in message 0.
      def header?(ids, old, at)
        return false if at >= HEADER
        a, b = [ids, old].map { |list| @text.call(list.first(at+1))[/effort is set to (\w+)/, 1] }
        a.nil? || a != b
      end

      # The tool a message is about: that of the result, or the calls'.
      def tool(message)
        return names(message).uniq.join(',').then { |s| s unless s.empty? } if message['role'] == 'assistant'
        return unless message['role'] == 'tool'
        call = @messages.reverse_each.flat_map { |m| m['role'] == 'assistant' ? Array(m['tool_calls']) : [] }
                        .find { |c| c['id'] && c['id'] == message['tool_call_id'] }
        name = call&.dig('function', 'name') || message['name']
        name if name.is_a?(String)
      end

      def names(message) = Array(message['tool_calls']).filter_map { |call| call.dig('function', 'name') }
    end

    # The last few misses with the tokens on either side of where they
    # part (--cache-explain-text), kept in memory only.
    class Texts
      KEEP = 50
      TOKENS = 24

      def initialize
        @lock = Mutex.new
        @list = []
      end

      def add(key, cause, part, history, ids)
        at = history.common
        entry = {t: Time.now.to_f.round(3), key: key, cause: cause, part: part, at: at,
                 before: ids[[at-TOKENS, 0].max...at], old: history.tokens[at, TOKENS], new: ids[at, TOKENS]}
        @lock.synchronize { @list = (@list << entry).last(KEEP) }
      end

      # Newest first.
      def to_a = @lock.synchronize { @list.reverse }
    end
  end
end
