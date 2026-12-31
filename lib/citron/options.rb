require 'optparse'
require_relative 'presets'
require_relative 'sampling'

module Citron
  # Every option of bin/citron, in one table: the command line, the config
  # file, presets, --help, --print-config, /props and docs/options.md all
  # read it. To add an option, add a row; then run rake docs.
  module Options
    # name: the long flag without its dashes, and the key in a config file.
    # type: Integer, Float, String or a list of words; :switch (--[no-]name)
    #   or :flag (--name).
    # arg: how --help writes the value. In brackets it may be left out, and
    #   the option then means what it means elsewhere (in the config file or
    #   the preset), or bare.
    # to: which hash of Config#server_arguments takes the value, if it was
    #   given: :server (Server.new; the option then needs --listen),
    #   :sampling (either mode) or :stdin (not with --listen). key: its name
    #   there, by default that of the option.
    # default: what applies if nobody gives a value; a callable gets the
    #   Config. Nothing passes it on: test/options_test.rb checks that it is
    #   the server's own. shown: how --help writes it.
    # check: a callable that returns what is wrong with a value, or nil.
    # parse: turns the text into the value, or raises InvalidArgument.
    # help: one short sentence. more: the rest of it, for docs/options.md.
    # list: takes a list in a config file. :names: and may be given again, to
    #   add to it.
    # path: a file or directory (~ works in a config file; clients of /props
    #   see only its name). secret: never shown. command: makes sense on the
    #   command line only.
    Option = Struct.new(:name, :type, :arg, :group, :help, :more, :default, :shown, :to, :key, :check, :parse, :bare, :aliases,
                        :path, :list, :secret, :command, keyword_init: true) do
      def optional? = !!arg&.start_with?('[')
      def valued? = !%i[switch flag].include?(type)

      def spellings
        names = [name, *aliases].map { |n| type == :switch ? "--[no-]#{n}" : "--#{n}" }
        names[0] += " #{arg}" if arg
        names
      end

      def default_text
        return shown if shown
        case default
        when nil, Proc then nil
        when true, false then default ? 'on' : 'off'
        else default.to_s
        end
      end

      # The help with the default, unless the help says it.
      def summary = default_text ? "#{help} (default #{default_text})" : help
    end

    # The settings cannot work together, or a config file has a mistake.
    # bin/citron exits with 78 (EX_CONFIG), which tells a service manager
    # not to try again.
    class Error < StandardError
      def status = 78
    end

    # A mistake in the command line itself, with the status such mistakes
    # have always had.
    class Usage < Error
      def status = 1
    end

    # N slots per GPU, each with context tokens if that is given. count may be
    # :auto.
    Slots = Struct.new(:count, :context) do
      def to_s = context ? "#{count}x#{context}" : count.to_s
    end
    # An option in brackets that was given without its value.
    BARE = Object.new.freeze

    POSITIVE = ->(v) { 'must be positive' unless v.positive? }
    NONNEGATIVE = ->(v) { 'must be nonnegative' if v.negative? }

    TABLE = []

    def self.option(name, type, **fields)
      fields[:key] ||= name.tr('-', '_').to_sym if fields[:to]
      TABLE << Option.new(name: name, type: type, group: @group, **fields).freeze
    end
    private_class_method :option

    def self.group(name)
      @group = name
      yield
    end
    private_class_method :group

    # A value that a row of the table refuses, and why. OptionParser puts the
    # argument in place of the reason where it was written --name=value.
    class Invalid < OptionParser::InvalidArgument
      attr_reader :why

      def initialize(why)
        super
        @why = why
      end
    end

    def self.invalid(why) = raise(Invalid, why)

    def self.parse_endpoint(text)
      case text
      when /\A([0-9]+)\z/
        host, port = '127.0.0.1', $1.to_i
      when /\A([\w.-]+|\[[^\[\]\s]+\]):([0-9]+)\z/
        host, port = $1.delete_prefix('[').delete_suffix(']'), $2.to_i
      else
        invalid 'expected PORT or HOST:PORT (use [IPv6]:PORT for IPv6)'
      end
      invalid 'port must be between 1 and 65535' unless port.between?(1, 65535)
      [host, port]
    end

    def self.parse_gpus(text)
      return :all if text == 'all'
      indexes = text.split(',', -1).map do |item|
        invalid 'expected GPU indexes such as 1 or 1,2, or all' unless item.match?(/\A[0-9]+\z/)
        item.to_i
      end
      invalid 'GPU indexes must be distinct' unless indexes.uniq.size == indexes.size
      invalid 'expected GPU indexes such as 1 or 1,2, or all' if indexes.empty?
      indexes.size == 1 ? indexes.first : indexes
    end

    def self.parse_names(text)
      names = text.split(',', -1).map(&:strip)
      invalid 'expected names with commas between them' if names.empty? || names.any?(&:empty?)
      names
    end

    def self.parse_sessions(text)
      return :auto if text == 'auto'
      number = Integer(text, exception: false)
      invalid 'must be positive or auto' unless number&.positive?
      number
    end

    def self.parse_retry_after(text)
      return :auto if text == 'auto'
      invalid 'must be auto or a positive number of seconds' unless text.match?(/\A[1-9][0-9]*\z/)
      text.to_i
    end

    # Slots, an array of them for the GPUs in the order of --gpu, or a hash of
    # them by GPU index.
    def self.parse_slots(text)
      return Slots.new(:auto) if text == 'auto'
      shape = lambda do |part|
        match = part.match(/\A([0-9]+)(?:x([0-9]+))?\z/)
        slots = Slots.new(match[1].to_i, match[2]&.to_i) if match
        invalid 'expected N or NxTOKENS, such as 4 or 4x170000' unless slots && slots.to_a.compact.all?(&:positive?)
        slots
      end
      return shape[text] unless text.match?(/[=,]/)
      return text.split(',', -1).map(&shape) unless text.include?('=')
      pairs = text.split(',', -1).map do |part|
        gpu, spec = part.split('=', 2)
        invalid 'expected GPU=NxTOKENS for each GPU, such as 1=4x170000,2=8x85000' unless spec && gpu.match?(/\A[0-9]+\z/)
        [gpu.to_i, shape[spec]]
      end
      invalid 'GPU indexes must be distinct' unless pairs.map(&:first).uniq.size == pairs.size
      pairs.to_h
    end

    def self.parse_slot_context(text)
      return :auto if text == 'auto'
      tokens = Integer(text, exception: false)
      invalid 'must be auto or a positive number of tokens' unless tokens&.positive?
      tokens
    end

    group 'Settings' do
      option 'config', String, arg: 'FILE', path: true, command: true,
             help: 'Read options from a YAML file; flags win over it',
             more: 'Keys are the names below. See docs/config.md.'
      option 'preset', String, arg: 'NAME', check: ->(v) { 'needs a name' if v.empty? },
             help: "Apply a named set: #{Presets::BUILT_IN.keys.first(3).join(', ')}, ...",
             more: 'The config file and flags win over it. NAME+loop adds looping on request. See docs/config.md for all of them.'
      option 'print-config', :flag, command: true,
             help: 'Print every setting and the memory plan, then exit',
             more: 'Each setting comes with where it is from: a flag, the config file, the preset or the default. Exits with 78 if the plan does not fit a GPU.'
      option 'list-gpus', :flag, command: true,
             help: 'List the GPUs with their memory and link, then exit'
    end

    group 'Model' do
      option 'model', String, arg: 'PATH', path: true,
             help: 'Target GGUF (first shard, required)'
      option 'draft', String, arg: 'FILE', path: true, shown: 'off',
             help: 'Use a Q8 DFlash2 drafter'
      option 'looped', String, arg: 'FILE', path: true, shown: 'off',
             help: 'Use the three-pass Qwen4 adapter (.safetensors)',
             more: 'For every request, unless --loop-on-request.'
      option 'loop-on-request', Integer, arg: '[TOKENS]', to: :server, key: :loop_context, bare: 65_536, shown: 'off',
             check: ->(v) { 'takes a positive number of tokens' unless v.positive? },
             help: 'Loop only requests with loop_passes 3, up to TOKENS',
             more: 'With --looped, run three passes only for requests that send loop_passes 3, one at a time per GPU and up to TOKENS of prompt and output each (65536 if left out); the others run the plain model.'
      option 'loop-draft', :switch, to: :server, default: true,
             help: 'With --loop-on-request, let looped requests speculate',
             more: 'Needs --draft.'
      option 'langfix', :flag, shown: 'off',
             help: 'Apply LangFix v4 to answer tokens'
      option 'mmproj', String, arg: 'FILE', path: true, to: :server, shown: 'off',
             check: ->(v) { 'file not found' unless File.file?(v) },
             help: 'Accept images, encoded with this vision projector'
    end

    group 'GPUs and slots' do
      option 'gpu', String, arg: 'INDEX[,INDEX...]|all', list: true, parse: method(:parse_gpus), shown: 'the best RDNA3 card',
             help: 'Vulkan GPUs to use',
             more: 'By default an RX 7900 XTX, else another RDNA3 Radeon. With --listen, a list serves one model replica per GPU behind one endpoint; list the fastest-linked GPU first. all takes every RDNA3 card, the widest PCIe link first. --list-gpus shows the indexes.'
      option 'slots', String, arg: 'N|NxTOKENS|auto', to: :server, key: :parallel, default: 1, parse: method(:parse_slots),
             help: 'Requests per GPU at a time, and tokens for each',
             more: 'Conversations that stay on the GPU at once. N alone splits --context-size between them; NxTOKENS gives each that many tokens. ' \
                   'GPUs may differ: 1=4x170000,2=8x85000 names them, and 4x170000,8x85000 goes by the order of --gpu. ' \
                   'auto takes the most slots (up to 8) of --slot-context tokens that fit.'
      option 'parallel', Integer, arg: 'N', check: POSITIVE,
             help: 'The same as --slots N'
      option 'context-size', Integer, arg: 'N', default: 262_144, check: POSITIVE,
             help: 'Tokens per GPU, split between its slots'
      option 'slot-context', String, arg: 'TOKENS|auto', parse: method(:parse_slot_context),
             help: 'Tokens per slot, instead of --context-size',
             more: 'auto takes the most that fit with the given --slots, in thousands.'
      option 'vram-reserve', Integer, arg: 'MIB', default: 0, check: NONNEGATIVE,
             help: 'GPU memory the plan must leave free',
             more: 'The plan is checked against the memory that is free on each GPU less this. auto (--slots, --slot-context) leaves 512 if this is 0.'
      option 'vram-check', :switch, default: true,
             help: 'Refuse to start if the memory plan does not fit',
             more: 'Checked before the model loads. With --no-vram-check the server starts, and a GPU whose memory runs out fails to load.'
      option 'batch-decode', :switch, to: :server, default: true,
             help: 'Decode requests in different slots in one GPU step'
      option 'slot-quantum', Integer, arg: 'N', to: :server, key: :quantum, default: 32, check: POSITIVE,
             help: 'Tokens before a request yields the GPU to another',
             more: 'Decoded tokens before a request yields the GPU to one in another slot.'
      option 'loop-quantum', Integer, arg: 'N', to: :server, shown: '--slot-quantum', check: POSITIVE,
             help: 'The same for a request with several passes',
             more: 'With --loop-on-request. Looped tokens take longer, so fewer of them make a turn of the same length.'
      option 'gpu-fail-after', Integer, arg: 'N', to: :server, default: 3, check: NONNEGATIVE,
             help: 'Failures in a row that take a GPU out of service',
             more: 'The other GPUs then serve alone. 0 never takes one out.'
      option 'gpu-retry', Float, arg: 'SECONDS', to: :server, default: 60, check: NONNEGATIVE,
             help: 'How often to load a GPU that is out of service',
             more: 'Skipped while other programs hold the memory that the model needs there, unless --no-vram-check. 0 for never.'
    end

    group 'Queue and scheduling' do
      option 'queue-depth', Integer, arg: 'N', to: :server, default: 8, check: NONNEGATIVE,
             help: 'Requests that may wait; more get 503',
             more: 'With a preset, twice the number of slots.'
      option 'queue-age-limit', Float, arg: 'SECONDS', to: :server, default: 30, check: NONNEGATIVE,
             help: 'Wait after which a request is as urgent as any',
             more: 'Requests may say how urgent they are (docs/api.md, Priority). One that has waited this long lets nobody else pass, so that none waits for ever. If most wait longer than this anyway, urgent ones gain little: raise it. 0 keeps the line in arrival order.'
      option 'client-priority-hints', :switch, to: :server, default: false,
             help: 'Heed what coding agents say of urgency',
             more: "The requests of their subagents then have low priority, and OpenAI's service_tier counts: priority as high, flex as low. Without it only citron.priority and X-Citron-Priority count, which nobody sends unasked. An agent that waits for its subagents gets slower by it while every slot is taken. See docs/clients.md."
      option 'reserve-slots', Integer, arg: 'N', to: :server, default: 0, check: NONNEGATIVE,
             help: 'Slots that only requests of high priority take',
             more: 'Of all GPUs together. The others run in the rest, so the first chat that sends high priority starts at once beside any number of agents. While that one runs, the others may have all the other slots, and a second chat waits. The slot is idle otherwise: one of eight costs the agents about 6% of their requests per hour (simulated). See docs/operations.md.'
      option 'prefill-turn', Integer, arg: 'TOKENS', to: :server, shown: '8192', check: POSITIVE,
             help: 'Prompt tokens to read before others get a turn',
             more: 'A multiple of the width in which the model reads prompts (4096 for the IQ3_XXS model in slots of 32,768 tokens or more). 4096 shortens the longest waits inside other replies by about a third, with as many requests an hour (simulated). No effect with --stable-prefill, which pauses at every grid point.'
      option 'max-request-seconds', Float, arg: 'N', to: :server, shown: 'no limit', check: POSITIVE,
             help: 'Longest a request may run; its reply then ends',
             more: 'Counted from the start of its run, not from its arrival. The reply ends as at its token limit, with finish_reason length and citron.deadline true.'
      option 'loop-queue', Integer, arg: 'N', to: :server, default: 0, check: NONNEGATIVE,
             help: 'Looped requests that may wait; more get 503',
             more: 'With --loop-on-request, each GPU runs one looped request at a time. So many more wait in line, where others may pass them.'
      option 'retry-after', String, arg: 'SECONDS|auto', to: :server, parse: method(:parse_retry_after), shown: '1',
             help: 'Retry-After of a request refused while busy',
             more: 'In seconds. auto estimates it from the queue, at most 30.'
      option 'shutdown-grace', Float, arg: 'N', to: :server, default: 5, check: NONNEGATIVE,
             help: 'Seconds running requests get to finish at shutdown',
             more: 'Then they are cancelled.'
    end

    group 'Cache' do
      option 'cache-sessions', String, arg: 'N|auto', to: :server, default: 4, parse: method(:parse_sessions),
             help: 'Cached sessions per GPU, active ones included',
             more: 'With a preset, twice the number of slots, but at least 4. auto leaves the limit to --cache-size.'
      option 'cache-size', Integer, arg: 'MIB', to: :server, key: :cache_ram, check: NONNEGATIVE,
             default: ->(config) { config.multi? ? 10_240 : 8192 }, shown: '8192, 10240 with more GPUs',
             help: 'Prompt cache in RAM',
             more: 'It takes less while the host is short of memory. All GPUs share it.'
      option 'cache-size-max', Integer, arg: 'MIB', to: :server, key: :cache_limit, check: NONNEGATIVE,
             default: ->(config) { config.multi? ? [20_480, config['cache-size']].max : config['cache-size'] }, shown: '--cache-size, 20480 with more GPUs',
             help: 'Most it may grow to',
             more: 'While the host keeps a tenth of its memory (at least 4 GiB) available.'
      option 'cache-storage', %w[file ram], arg: 'MODE', to: :server, parse: :to_sym.to_proc, default: :ram,
             help: 'Where the prompt cache is: file or ram'
      option 'cache-sync', :switch, to: :server, default: ->(config) { config.multi? }, shown: 'on with more GPUs',
             help: 'Copy idle conversations to RAM early',
             more: 'In the background, so that parking or moving them is cheap.'
      option 'pin-prefixes', Integer, arg: 'N', to: :server, default: 0, check: NONNEGATIVE,
             help: 'Keep up to N openings that conversations share',
             more: 'Prompt openings that several conversations share (such as a long system prompt), every 8192 tokens, and up to 3N shorter ones (2048, 4096 or 6144 tokens), for any conversation on any GPU to start from.'
      option 'hold-openings', Float, arg: 'SECONDS', to: :server, default: 0, check: NONNEGATIVE,
             help: 'Wait while another request reads the same opening',
             more: 'For at most so long, a new conversation waits for a request in another slot of its GPU to read the opening they share (2048 tokens or more), then starts from there. Needs --pin-prefixes; 0 for never.'
      option 'share-prefixes', :switch, to: :server, default: true,
             help: "Start from another key's conversation that opens alike",
             more: 'A new conversation starts from another key\'s parked conversation that opens the same way. With --pin-prefixes, the opening where two such conversations part is pinned.'
      option 'protect-siblings', :switch, to: :server, default: true,
             help: "Copy, not take, what agents of one key share",
             more: 'When agents share one prompt_cache_key, a new one copies the opening it has in common with another\'s parked conversation and leaves that conversation in the cache, instead of taking it out and dropping the rest. Not with --cache-storage file.'
      option 'cache-park-thin', :switch, to: :server, default: false,
             help: 'When full, drop checkpoints before conversations',
             more: 'Checkpoints in the middle of the oldest parked conversations go first. More conversations stay, and a rewrite far back in one computes more again.'
      option 'stable-prefill', Integer, arg: '[GRID]', to: :server, bare: true, shown: 'off',
             check: ->(v) { 'grid must be 512, 1024 or 2048' unless [512, 1024, 2048].include?(v) },
             help: 'Same GPU work for a prompt whatever was cached',
             more: 'So a prompt\'s logits do not depend on the cache: prefill and resume only every GRID tokens (512, 1024 or 2048; 2048 if left out), computing the rest (earlier replies too) again.'
      option 'stable-prefill-draft-window', :switch, to: :server, key: :stable_draft_window, default: false,
             help: 'Draft from the last 2048 tokens only',
             more: 'With --stable-prefill and --draft, feed the drafter only the last 2048 tokens of a prompt, as without --stable-prefill, instead of every token.'
      option 'stable-header', :switch, to: :server, default: true,
             help: "Keep the prompt's first line if thinking goes off",
             more: 'Turning thinking off for one request (enable_thinking false) or tool_choice none keeps the prompt\'s first line, so the conversation\'s cache holds. Off writes effort off and drops the tools there.'
      option 'cache-disk', String, arg: 'DIR', path: true, to: :server, shown: 'off',
             help: 'Keep the prompt cache in DIR across restarts',
             more: 'Written when the server stops, loaded on demand after it starts.'
      option 'cache-disk-size', Integer, arg: 'MIB', to: :server, key: :cache_disk_mib, default: 65_536, check: POSITIVE,
             help: 'Most the disk tier holds; the oldest go first'
      option 'cache-disk-ttl', Float, arg: 'HOURS', to: :server, default: 24, check: POSITIVE,
             help: 'Hours a disk entry stays usable'
      option 'cache-disk-save-seconds', Float, arg: 'N', to: :server, key: :cache_disk_save, default: 30, check: NONNEGATIVE,
             help: 'Most time a shutdown spends writing the cache to disk'
      option 'cache-disk-overflow', Float, arg: 'GIB', to: :server, default: 0, check: NONNEGATIVE,
             help: 'GiB an hour of evicted conversations to write',
             more: 'With --cache-disk, write up to this much an hour of the conversations evicted from RAM while the server runs, so that a later request of their key loads them instead of prefilling. 0 writes only at shutdown.'
    end

    group 'Sampling defaults' do
      option 'max-output-tokens', Integer, arg: 'N', check: POSITIVE, shown: 'the remaining context',
             help: 'Output token cap'
      option 'seed', Integer, arg: 'N', to: :sampling, shown: 'random per request',
             help: 'Sampling seed',
             more: 'Without --listen, 1 by default, or 42 with --draft.'
      option 'reasoning', Sampling::EFFORTS, arg: 'LEVEL', to: :sampling, default: Sampling::DEFAULT_EFFORT,
             help: "Effort: #{Sampling::EFFORTS.join(', ')}"
      option 'temperature', Float, arg: 'N', to: :sampling, default: ->(config) { config['reasoning'] == 'off' ? 0.7 : 1.0 }, shown: '1.0, 0.7 with reasoning off',
             help: 'Temperature; 0 for greedy'
      option 'reasoning-temperature', Float, arg: 'N', to: :sampling, default: ->(config) { config['temperature'] }, shown: '--temperature',
             help: 'Temperature while it reasons'
      option 'top-p', Float, arg: 'P', to: :sampling, default: ->(config) { config['reasoning'] == 'off' ? 0.8 : 0.95 }, shown: '0.95, 0.80 with reasoning off',
             help: 'Nucleus probability'
      option 'top-k', Integer, arg: 'K', to: :sampling, default: 20,
             help: "Candidate count from 1 to #{Sampling::MAX_TOP_K}"
      option 'min-p', Float, arg: 'P', to: :sampling, default: 0,
             help: 'Least probability relative to the likeliest token'
      option 'presence-penalty', Float, arg: 'N', to: :sampling, default: ->(config) { config['reasoning'] == 'off' ? 1.5 : 0.0 }, shown: '0, 1.5 with reasoning off',
             help: 'Penalty for tokens that appeared'
      option 'repetition-penalty', Float, arg: 'N', to: :sampling, default: 1, aliases: %w[repetition-penaly],
             help: 'Factor against tokens that appeared'
    end

    group 'Replies' do
      option 'thinking-guard', :switch, to: :server, default: false,
             help: 'An end token while thinking starts the answer',
             more: 'While a reply is still thinking, an end token closes the thinking block instead of ending the reply, so that an answer follows. See docs/output.md for this group.'
      option 'reasoning-budget', Integer, arg: 'N', to: :server, shown: '-1', check: ->(v) { 'must be -1 or nonnegative' if v < -1 },
             help: 'Reasoning tokens before the answer; -1 for no limit',
             more: 'After them the thinking block is closed, for requests that do not set reasoning_budget_tokens.'
      option 'answer-reserve', Integer, arg: 'N', to: :server, default: 1024, check: NONNEGATIVE,
             help: 'Tokens that --thinking-guard keeps for the answer',
             more: 'Of a reply\'s limit, or half of a small limit.'
      option 'thinking-loop-detect', %w[off log act], arg: 'MODE', to: :server, default: 'log',
             help: 'Reasoning that repeats itself: off, log or act',
             more: 'log counts it; act closes the thinking block too.'
      option 'tool-call-recovery', %w[off safe lenient], arg: 'MODE', to: :server, default: 'safe',
             help: 'Tool calls with a missing tag: off, safe or lenient',
             more: 'safe accepts a whole call without </tool_call> at the end of a reply; lenient also one without </function>, and calls written as JSON.'
      option 'honor-parallel-tool-calls', :switch, to: :server, default: false,
             help: 'One tool call a reply for clients that ask so',
             more: 'End the reply after its first tool call if the request has parallel_tool_calls false (disable_parallel_tool_use in /v1/messages). By default that field is ignored.'
      option 'guided-output', :switch, to: :server, default: false,
             help: 'Hold JSON answers and tool calls to a schema',
             more: 'Accept response_format json_object and json_schema, and hold strict and required tool calls to their schemas, choosing among the 64 likeliest tokens.'
      option 'guided-fallback', %w[fail relax], arg: 'MODE', to: :server, default: 'fail',
             help: 'Where no token fits the format: fail or relax',
             more: 'With --guided-output: fail the request, or go on unguided and report valid: false.'
      option 'draft-copy', :switch, to: :server, default: false,
             help: 'Also draft by copying from the conversation',
             more: 'With --draft: a request that decodes alone also proposes what followed the last time its last tokens appeared.'
    end

    group 'API and access' do
      option 'listen', String, arg: '[ENDPOINT]', parse: method(:parse_endpoint), bare: ['127.0.0.1', 8080], shown: '127.0.0.1:8080',
             help: 'Serve HTTP on PORT or HOST:PORT',
             more: 'Without it, citron answers one prompt from stdin. A port alone binds to loopback.'
      option 'model-id', String, arg: 'NAME', to: :server, shown: 'from the GGUF',
             help: 'Model ID that the API reports'
      option 'model-alias', String, arg: 'NAME[,NAME...]', to: :server, list: :names, parse: method(:parse_names), shown: 'none',
             help: 'Other model IDs that requests may use',
             more: 'For clients that ask for a model by a name of their own. All get the same model, and any other name is refused. May be given again to add more, such as --model-alias claude-haiku-5-5.'
      option 'api-key', String, arg: 'KEY', to: :server, secret: true, shown: 'off', check: ->(v) { 'needs a key' if v.strip.empty? },
             help: 'Ask every request for this key',
             more: 'As a bearer token, as x-api-key, or in a browser as the password (the user name does not matter). GET /health needs none. Other users of this machine can read a command line: prefer --api-key-file, or the config file.'
      option 'api-key-file', String, arg: 'FILE', path: true, to: :server, shown: 'off',
             check: ->(v) { 'file not found' unless File.file?(v) },
             help: 'The same, with the key in a file',
             more: 'The whole file is the key, without the blanks around it.'
      option 'check-host', :switch, to: :server, default: false,
             help: 'Refuse requests for a host name that is not ours',
             more: 'This stops a web page that makes its own name resolve to this machine. Ours are localhost, 127.0.0.1, [::1], the address that a request came to, the --listen host and those of --allow-host. Without it such requests are served, logged once per name and counted in citron_foreign_host_requests_total.'
      option 'allow-host', String, arg: 'NAME[,NAME...]', to: :server, list: :names, parse: method(:parse_names), shown: 'none',
             help: 'Host names that are ours too',
             more: 'Such as the name that a reverse proxy passes on: --allow-host citron.home.arpa. May be given again to add more. /admin then needs --admin-token, because a request that a proxy passes on can look like one from this machine.'
      option 'sse-keepalive', Float, arg: 'SECONDS', to: :server, check: NONNEGATIVE, shown: '15 for newer APIs',
             help: 'Keep-alive on streams silent for so long',
             more: '15 for /v1/messages and /v1/responses, 0 (never) for the others. It is there so that a client or a proxy does not give up on a request that waits or prefills.'
      option 'admin-token', String, arg: 'TOKEN', to: :server, secret: true, shown: 'this machine only', check: ->(v) { 'needs a token without spaces' unless v.match?(/\A\S+\z/) },
             help: 'Let whoever sends it use /admin',
             more: 'From anywhere, as Authorization: Bearer TOKEN; without this option /admin answers only on this machine, and not with --allow-host. Set it behind a reverse proxy. /admin takes GPUs out of service and back. Other users of the machine can read a command line, so prefer a config file. See docs/operations.md.'
    end

    group 'Logging' do
      option 'request-log', String, arg: 'DIR', path: true, to: :server, shown: 'in memory only',
             help: 'Keep request records and the log in DIR',
             more: 'A record of every request (speeds, cache use) and a copy of the server log, in hourly files, for the dashboard at /dashboard and later analysis.'
      option 'request-log-hours', Float, arg: 'N', to: :server, default: 24, check: POSITIVE,
             help: 'Hours of request records and logs to keep'
      option 'cache-explain-text', :switch, to: :server, default: false,
             help: 'Keep the text around the last 50 cache misses',
             more: 'In memory only, old and new, for GET /stats/misses/text on this machine. It quotes prompts, and is never logged.'
    end

    group 'Experimental' do
      option 'batch-speculate', :switch, to: :server, default: false,
             help: 'Let 2 to 4 decoding requests speculate together',
             more: 'With --draft and batched decode: their draft tokens share one verification pass (prototype).'
      option 'draft-batch-min', Integer, arg: 'N', to: :server, default: 2, check: ->(v) { 'must be at least 2' unless v >= 2 },
             help: 'Decoding requests from which to batch, not draft',
             more: 'With --draft and batched decode, batch once N requests decode at once; fewer speculate.'
      option 'draft-batch-adapt', :switch, to: :server, default: false,
             help: 'Let 2 or 3 requests draft in turns if that is faster',
             more: 'With --draft, let 2 or 3 concurrent requests keep speculating in turns while that measures faster than their batched steps. Measured slower on a 7900 XTX.'
    end

    group 'Stdin generation (without --listen)' do
      option 'raw-prompt', :flag, to: :stdin, shown: 'off',
             help: 'Complete stdin verbatim',
             more: 'Preformatted chat prompts are preserved without it too.'
      option 'prefill-batch', Integer, arg: 'N', to: :stdin, shown: 'automatic',
             help: 'Prompt batch width'
      option 'dflash2-confidence', Float, arg: 'P', to: :stdin, default: 0.35,
             help: 'Draft confidence cutoff'
      option 'dflash2-width', Integer, arg: 'N', to: :stdin, default: 8,
             help: 'Draft block width with its anchor: 2, 4 or 8'
      option 'dflash2-adaptive', :switch, to: :stdin, shown: 'on for greedy',
             help: 'Adaptive verification',
             more: 'Off for sampling. Always on with --listen.'
    end

    TABLE.freeze
    BY_NAME = TABLE.to_h { |option| [option.name, option] }.freeze

    EXAMPLES = [
      ['One GPU:', 'citron --listen --model target.gguf'],
      ['Two GPUs with 4 slots of 170,000 tokens each, and a drafter:',
       'citron --listen 2001 --gpu 1,2 --slots 4x170000 --model target.gguf --draft drafter.gguf'],
      ['The same with looping for requests that ask for it, from a file:', 'citron --listen --config citron.yml --preset agents-8+loop']
    ].freeze

    USAGE = "Usage: citron --listen [ENDPOINT] --model PATH [options]\n       citron --model PATH [options] < PROMPT.txt\n".freeze

    def self.help
      text = "#{USAGE}\n"
      EXAMPLES.each { |title, line| text += "#{title}\n  #{line}\n" }
      TABLE.group_by(&:group).each do |group, options|
        text += "\n#{group}\n"
        options.each { |option| text += "  #{option.spellings.first.ljust(27)}  #{option.summary}\n" }
      end
      text + "\nEvery option in full: docs/options.md. Config files and presets: docs/config.md.\n"
    end

    # docs/options.md (rake docs).
    def self.markdown
      text = +"# Options\n\n<!-- Written by `rake docs` from lib/citron/options.rb. Change it there. -->\n\n" \
              "Every option of `bin/citron`. The same names, without the dashes, work in a [config file](config.md).\n"
      TABLE.group_by(&:group).each do |group, options|
        text << "\n## #{group}\n\n| Option | What it does | Default |\n| --- | --- | --- |\n"
        options.each do |option|
          names = option.spellings.map { |name| "`#{name.gsub('|', '\\|')}`" }.join('<br>')
          text << "| #{names} | #{["#{option.help.delete_suffix(', ...')}.", *option.more].join(' ').gsub('|', '\\|')} | #{option.default_text || '-'} |\n"
        end
      end
      text
    end

    # The options of a command line (or of the lines of a config file that
    # were turned into one), by name.
    def self.parse(argv, file: false)
      given = {}
      parser = OptionParser.new do |opts|
        TABLE.each { |option| define(opts, option, given) }
        opts.on('-h', '--help') { puts help; exit } unless file
      end
      rest = parser.parse(argv)
      raise OptionParser::NeedlessArgument, rest.first unless rest.empty?
      given
    end

    # Beginnings that were enough for these options, as OptionParser allows,
    # until others came to share them. Neither help nor the docs list them.
    SHORT = {'listen' => %w[lis list], 'context-size' => %w[con], 'slot-quantum' => %w[slo slot slot-], 'model-id' => %w[model-],
             'presence-penalty' => %w[pres prese], 'reasoning-temperature' => %w[reasoning-],
             'queue-depth' => %w[que queu queue queue-], 'prefill-batch' => %w[pref prefi prefil prefill prefill-],
             'max-output-tokens' => %w[max max-]}.freeze

    def self.define(opts, option, given)
      types = option.valued? && option.type != String ? [option.type] : []
      short = SHORT.fetch(option.name, []).map { |name| "--#{name}" }
      opts.on(*option.spellings, *short, *types) do |value|
        given[option.name] = if value.nil?
                               # Said again, --listen keeps the endpoint it has.
                               option.name == 'listen' ? given.fetch('listen', BARE) : BARE
                             else
                               value = option.parse.call(value) if option.parse
                               problem = option.check&.call(value)
                               invalid "#{option.name} #{problem}" if problem
                               # A list of names grows with each time it is given.
                               option.list == :names ? [*given[option.name], *value] : value
                             end
      end
    end
    private_class_method :define

    # The Config of a command line. devices: lists the GPUs, for --gpu all.
    def self.resolve(argv, devices: -> { Compute.devices })
      flags = parse(argv)
      file = flags['config'] ? ConfigFile.read(flags['config']) : ConfigFile::NONE
      name = flags['preset'] || file.options['preset']
      preset = name ? preset_options(name, file.presets) : {}
      Config.new([[:flag, flags], [:file, file.options], [:preset, preset]], preset: name, devices: devices)
    end

    # What NAME[+loop] sets. own: the presets of the config file.
    def self.preset_options(spec, own = {})
      name, *modifiers = spec.split('+', -1)
      built_in = Presets::BUILT_IN[name]&.options&.map { |key, text| "--#{key}=#{text}" }
      options = own[name] || (parse(built_in, file: true) if built_in)
      unless options
        known = Presets::BUILT_IN.keys + own.keys
        raise Error, "unknown preset '#{name}'#{suggestion(name, known) || ". There are #{known.join(', ')}"}"
      end
      modifiers.reduce(options) do |all, modifier|
        preset = Presets::MODIFIERS[modifier] or raise Error, "unknown preset '#{spec}': only +#{Presets::MODIFIERS.keys.join(' or +')} may follow the name"
        all.merge(parse(preset.options.map { |key, text| "--#{key}=#{text}" }, file: true))
      end
    end

    def self.suggestion(word, known)
      require 'did_you_mean'
      near = DidYouMean::SpellChecker.new(dictionary: known).correct(word).first
      ". Did you mean '#{near}'?" if near
    rescue LoadError
      nil
    end
  end
end

require_relative 'config'
