module Citron
  # What the numbers of a window (Dashboard.report) say about the settings of
  # the server and the requests of its clients. Rules only suggest: nothing is
  # ever changed. The thresholds are starting points, not laws.
  #
  # Every item has id, level (warn: something is lost; info: worth knowing),
  # title (one line), text (the numbers and what they mean) and try (what to
  # do about it, naming the option or the preset).
  module Advice
    # Fewer finished requests than this say nothing about requests.
    ENOUGH = 50
    FULL_SHARE, FULL_WAIT_MS = 0.30, 2000
    WAIT_SHARE = 0.40
    LOST_SHARE = 0.05
    EVICTED_SHARE = 0.05
    LENGTH_SHARE, BUDGET_SHARE = 0.02, 0.10
    DRAFT_ACCEPTANCE = 0.25
    # Cards that decode at speeds this far apart with about the same rows.
    CARD_GAP, ROWS_GAP = 0.15, 0.10
    SMALL_CONTEXT = 0.50
    # Slots become smaller only on the word of a whole day, of which the server
    # ran for some hours, and stay so much larger than its largest request.
    DAY_SECONDS, RAN_SECONDS, SPARE = 0.9*86_400, 6*3600, 0.20
    # Presets with more slots than usual, and the tokens of each.
    ROOMIER = {'agents-16' => [8, 85_000], 'agents-12' => [6, 113_000]}.freeze
    MOST_SLOTS = 8
    IDLE_SHARE = 0.50
    HOT_DEGREES = 5
    GIB = 1024.0**3

    # What to change for each cause of a cache miss (CacheMiss::CAUSES).
    CAUSES = {
      'reply_resent_differently' => ['Replies come back changed', 'Send each reply back exactly as it came, its reasoning and tool calls included.'],
      'earlier_text_changed' => ['Earlier messages change between turns', 'Append to the conversation instead of rewriting it; put text that changes into the last message.'],
      'system_changed' => ['The system prompt changes between turns', 'Move what changes in it, such as dates and file lists, into the last message.'],
      'tools_changed' => ['The tool list changes between turns', 'Send the same tools in the same order for the whole conversation; tool_choice "none" turns them off for one turn.'],
      'effort_changed' => ['The reasoning effort changes within conversations', 'Keep one reasoning_effort per conversation, and bound single turns with reasoning_budget_tokens.'],
      'new_branch' => ['Several agents share a cache key', 'Give each agent its own prompt_cache_key, or keep more openings with --pin-prefixes.'],
      'new_key' => ['Conversations change their cache key', 'Keep one prompt_cache_key for as long as a conversation lasts.'],
      'key_busy' => ['Requests with the same cache key run at once', 'Give requests that run side by side a prompt_cache_key each.'],
      'evicted' => ['Conversations are dropped before they return', nil]
    }.freeze

    # These need no number of finished requests: a server that refuses all has none.
    ALWAYS = %i[unserved full hot].freeze
    Rules = [*ALWAYS, *%i[sharing cache evictions length_caps drafts cards small_contexts idle]].freeze

    # window: Dashboard.report, with symbol keys, and as day what the last 24
    # hours held (Dashboard.day). settings: the options in force, by name
    # (Config#to_h), or {}.
    # Returns {requests:, needed:, items: [...]}, the gravest item first.
    def self.for(window, settings = {})
      done = window[:summary][:ok]
      items = (done < ENOUGH ? ALWAYS : Rules).filter_map { |rule| send(rule, window, settings || {})&.then { |item| {id: rule, **item} } }
      {requests: done, needed: ENOUGH, items: items.sort_by.with_index { |item, i| [item[:level] == 'warn' ? 0 : 1, i] }}
    end

    class << self
      private

      # More room would not have helped these: no GPU served, or those that did
      # had only smaller slots.
      def unserved(window, _settings)
        n = window[:refused]['unavailable'].to_i
        return unless n.positive?
        {level: 'warn', title: 'Requests found no GPU to serve them', text: "#{count(n, 'request')} #{n == 1 ? 'was' : 'were'} refused while no GPU was in service, or none with slots as long as the prompt.",
         try: 'Look at the GPUs under Now: one that failed or was drained can be brought back there.'}
      end

      def full(window, settings)
        s, wait = window[:saturation], (window[:summary][:queue_ms]&.fetch(:p95) if window[:summary][:ok] >= ENOUGH)
        busiest = s[:gpus].filter_map { |g| g[:full_share] }.max
        refused = window[:refused]['queue_full'].to_i
        looped = window[:refused]['loop_busy'].to_i
        # Behind slots that are kept for urgent requests, others wait while a
        # slot is free: then only the waiting tells.
        kept = s[:reserved].to_i
        crowded = (kept.positive? ? s[:queue_mean] : busiest).to_f > FULL_SHARE && wait.to_f > FULL_WAIT_MS
        if refused.zero? && !crowded
          return unless looped.positive?
          return {level: 'warn', title: "#{count(looped, 'looped request')} found no place", text: 'Each GPU runs one request with several passes at a time.',
                  try: 'Let some wait with --loop-queue 4.'}
        end
        text = []
        text << "Every slot of a GPU was in use #{percent(busiest)} of the time." if busiest
        text << "#{format('%.1f', s[:queue_mean])} requests waited on average, while #{count(kept, 'slot')} #{kept == 1 ? 'was' : 'were'} kept for high priority." if kept.positive? && s[:queue_mean]
        text << "One request in 20 waited more than #{seconds(wait)} for a slot." if wait.to_f >= 100
        text << "#{count(refused, 'request')} #{refused == 1 ? 'was' : 'were'} refused because the queue was full." if refused.positive?
        {level: 'warn', title: 'The server is too small for its load at times', text: text.join(' '), try: more_room(window, settings, refused)}
      end

      # A longer queue if requests were refused, and more slots if they are
      # long enough for every request of a day.
      def more_room(window, settings, refused)
        ways = []
        ways << "Raise --queue-depth to #{[2*settings['queue-depth'].to_i, 16].max} so that requests wait instead of being refused." if refused.positive?
        day, name = window[:day], roomier(window)
        if name
          ways << more_slots(name, day)
        elsif day && known?(day)
          ways << "More slots would be shorter ones, and the largest request of the last 24 hours held #{thousands(day[:largest])} tokens." if most_slots(window) < MOST_SLOTS
        else
          ways << 'Whether more and shorter slots would do takes a day of requests to tell.'
        end
        ways << 'Send fewer requests at once, or say which are urgent (docs/api.md, Priority).' unless refused.positive? || name
        ways.join(' ')
      end

      def known?(day) = day[:seconds] >= DAY_SECONDS && day[:ran] >= RAN_SECONDS && day[:requests] >= ENOUGH && day[:largest].to_i.positive?
      def most_slots(window) = window[:saturation][:gpus].map { |g| g[:slots].to_i }.max.to_i

      # The preset with the most slots that would have held every request of
      # the last 24 hours with some to spare, if it has more than now.
      def roomier(window)
        day = window[:day]
        return unless day && known?(day)
        ROOMIER.find { |_, (slots, tokens)| slots > most_slots(window) && day[:largest] <= (1-SPARE)*tokens }&.first
      end

      def more_slots(name, day)
        slots, tokens = ROOMIER.fetch(name)
        "Try --preset #{name} instead of --slots, --parallel and --context-size: #{slots} slots of #{thousands(tokens)} tokens per GPU. That it is faster is estimated, not measured on your cards. " \
          "The largest request of the last 24 hours held #{thousands(day[:largest])} tokens, prompt and reply. A prompt longer than a slot is refused, and a reply that does not fit is cut off."
      end

      def sharing(window, settings)
        slow = window[:slow_first_tokens] or return
        share = slow[:share].values_at('gpu_wait', 'prefill_blocked').sum
        return unless share > WAIT_SHARE && slow[:ttft_ms] > 1000
        # With a grid, a prompt pauses more often than that already.
        shorter = '--prefill-turn 4096' unless settings['stable-prefill'] || settings['prefill-turn']
        {level: 'warn', title: 'Slow first tokens mostly wait for other requests',
         text: "In the slowest 5% of first tokens (#{seconds(slow[:ttft_ms])} and more), #{percent(share)} of the time went to other requests' turns on the GPU, " \
               'most often a long prompt that was being read.',
         try: "#{shorter ? "Shorten the turns of long prompts with #{shorter}" : 'Send long prompts one after another'}, or make fewer prompts long: see the cache above."}
      end

      def cache(window, _settings)
        worst = window[:misses].reject { |m| m[:cause] == 'evicted' }.max_by { |m| m[:lost_tokens].to_i } or return
        prompt = window[:summary][:prompt_tokens]
        lost = worst[:lost_tokens].to_i
        return unless prompt.positive? && lost.fdiv(prompt) > LOST_SHARE && (title, remedy = CAUSES[worst[:cause]])
        where = [worst[:role] && "in #{role(worst)}", ("conversations #{worst[:keys].join(', ')}#{' and others' if worst[:key_count].to_i > worst[:keys].size}" unless worst[:keys].empty?)].compact
        {level: 'warn', title: title,
         text: "#{count(worst[:requests], 'request')} lost #{thousands(lost)} cached tokens to this, #{percent(lost.fdiv(prompt))} of all prompt tokens" \
               "#{" (#{where.join('; ')})" unless where.empty?}.",
         try: remedy}
      end

      def role(miss)
        case miss[:role]
        when 'tool' then miss[:tool] ? "results of the tool #{miss[:tool]}" : 'tool results'
        when 'assistant' then miss[:tool] ? "calls of the tool #{miss[:tool]}" : 'assistant messages'
        when 'header' then 'the line that names the effort'
        when 'tools' then 'the tool list'
        when 'system' then 'the system prompt'
        else "#{miss[:role]} messages"
        end
      end

      def evictions(window, settings)
        evicted = window[:misses].select { |m| m[:cause] == 'evicted' }.sum { |m| m[:requests] }
        return unless evicted.fdiv(window[:summary][:ok]) > EVICTED_SHARE
        memory = window[:memory]
        by_count = window[:evictions]['count'].to_i > window[:evictions]['bytes'].to_i
        spare = memory[:host_available_bytes].to_i - (memory[:host_floor_bytes] || 4*GIB)
        title = CAUSES['evicted'].first
        text = "#{count(evicted, 'request')} (#{percent(evicted.fdiv(window[:summary][:ok]))}) came back after the cache had dropped their conversation."
        return {level: 'warn', title: title, text: "#{text} Most were dropped because of the number of conversations, not their size.", try: 'Set --cache-sessions auto.'} if by_count
        if spare > 4*GIB && memory[:store_limit_bytes]
          larger = ((memory[:store_limit_bytes] + spare/2)/1024**2/1024).floor*1024
          return {level: 'warn', title: title, text: "#{text} The host has #{gib(spare)} GiB to spare.", try: "Try --cache-size-max #{larger}."}
        end
        {level: 'warn', title: title, text: "#{text} The host has little memory to spare.",
         try: settings['cache-disk'] ? 'Let evicted conversations go to disk with --cache-disk-overflow 20.' : 'Keep evicted conversations on a disk: --cache-disk DIR --cache-disk-overflow 20.'}
      end

      def length_caps(window, _settings)
        done = window[:summary][:ok]
        # --max-request-seconds ends a reply for the same reason.
        capped = window[:summary][:finish_reasons]['length'].to_i - window[:summary][:deadline_ends].to_i
        ended = window[:summary][:budget_ends].to_i
        if capped.fdiv(done) > LENGTH_SHARE
          {level: 'warn', title: 'Replies are cut off by their token limit', text: "#{count(capped, 'reply', 'replies')} (#{percent(capped.fdiv(done))}) ended at the limit, not at their end.",
           try: 'Raise max_tokens in those requests, or start the server with --thinking-guard so that reasoning leaves room for the answer.'}
        elsif ended.fdiv(done) > BUDGET_SHARE
          {level: 'info', title: 'Reasoning often runs into its budget', text: "A budget ended the reasoning of #{count(ended, 'reply', 'replies')} (#{percent(ended.fdiv(done))}).",
           try: 'Raise reasoning_budget_tokens or --reasoning-budget, or ask for a lower reasoning_effort.'}
        end
      end

      def drafts(window, _settings)
        share = window[:summary][:draft_acceptance]
        return unless share && share < DRAFT_ACCEPTANCE && window[:summary][:draft_tokens].to_i >= 10_000
        {level: 'info', title: 'Few drafted tokens hold', text: "The target accepted #{percent(share)} of what the drafter proposed. Below a quarter, drafting may cost more than it saves.",
         try: 'Compare the decode speed of a run without --draft.'}
      end

      def cards(window, _settings)
        rated = window[:saturation][:gpus].select { |g| g[:decode_per_second] && g[:rows_mean] && g[:requests].to_i >= 20 }
        slow, fast = rated.minmax_by { |g| g[:decode_per_second] }
        return if slow.nil? || slow.equal?(fast)
        return if (slow[:rows_mean]-fast[:rows_mean]).abs > ROWS_GAP*fast[:rows_mean]
        gap = 1 - slow[:decode_per_second]/fast[:decode_per_second]
        return unless gap > CARD_GAP
        {level: 'info', title: "#{slow[:gpu]} decodes slower than #{fast[:gpu]}",
         text: format('%.0f against %.0f tokens a second for a request in the middle, with about as many sharing each step.', slow[:decode_per_second], fast[:decode_per_second]),
         try: 'Compare temperature, power and PCIe link of the two under Hardware. List the faster card first in --gpu.'}
      end

      def hot(window, _settings)
        list = window[:hardware].to_a.filter_map do |g|
          sensor, degrees = g[:temp_c].to_h.find { |name, t| (limit = g[:temp_crit_c].to_h[name]) && t >= limit-HOT_DEGREES }
          "#{g[:gpu]}: #{sensor} at #{degrees} °C of #{g[:temp_crit_c][sensor]}" if sensor
        end
        return if list.empty?
        {level: 'warn', title: 'A GPU is close to its temperature limit', text: "#{list.join('; ')}. It slows down to stay under it.", try: 'Check its fans and airflow, or lower its power cap.'}
      end

      def small_contexts(window, settings)
        # Then that is what to begin with.
        return if full(window, settings) || unserved(window, settings)
        day = window[:day]
        slot = window[:saturation][:gpus].filter_map { |g| g[:n_ctx] }.max
        return unless day && slot && known?(day) && day[:largest] < SMALL_CONTEXT*slot && most_slots(window) < MOST_SLOTS
        name = roomier(window)
        {level: 'info', title: 'Slots are larger than any request', text: "The largest request of the last 24 hours held #{thousands(day[:largest])} tokens, #{percent(day[:largest].fdiv(slot))} of a slot. The same memory can hold more slots.",
         try: name ? "If requests wait for a slot: #{more_slots(name, day)}" : "If requests wait for a slot, try more --slots of #{thousands((day[:largest]/(1-SPARE)/1000).ceil*1000)} tokens or more; --print-config shows whether a choice fits. That it is faster is estimated, not measured on your cards."}
      end

      def idle(window, _settings)
        s = window[:saturation]
        busy = s[:busy_share] or return
        return unless [nil, 'ok'].include?(window[:health]) && busy < IDLE_SHARE && s[:queue_seconds].to_f < 1 && window[:refused].slice('queue_full', 'unavailable').empty?
        {level: 'info', title: 'The server has room to spare', text: "Slots were in use #{percent(busy)} of the time and hardly anything waited. If work feels slow, the server is not what limits it.",
         try: 'Let the clients send more requests at once.'}
      end

      def percent(share) = share < 0.1 ? format('%.1f%%', 100*share).sub('.0%', '%') : format('%.0f%%', 100*share)
      def seconds(ms) = ms < 1000 ? format('%d ms', ms) : ms < 10_000 ? format('%.1f s', ms/1000.0) : format('%d s', (ms/1000.0).round)
      def gib(bytes) = format('%.0f', bytes/GIB)
      def count(n, one, many = "#{one}s") = "#{n} #{n == 1 ? one : many}"
      def thousands(n) = n >= 1_000_000 ? format('%.1fM', n/1e6) : n >= 1000 ? format('%dK', (n/1000.0).round) : n.to_s
    end
  end
end
