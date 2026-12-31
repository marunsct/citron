require 'minitest/autorun'
require 'shellwords'
require 'tempfile'
require_relative '../lib/citron/options'
require_relative '../lib/citron/server'

class OptionsTest < Minitest::Test
  include Citron
  GGUF_FILE = File.expand_path('../deps/llama.cpp/models/ggml-vocab-qwen35.gguf', __dir__)
  PLAIN = {context_size: 262_144, gpu_index: nil, draft: nil, looped: nil, langfix: false}.freeze

  def resolve(line, **options) = Options.resolve(line.shellsplit, devices: -> { [] }, **options)

  def with_file(text)
    Tempfile.create(['citron', '.yml']) do |file|
      file.write(text)
      file.flush
      yield file.path
    end
  end

  def file(text, line = '') = with_file(text) { |path| resolve("--config #{path} #{line}") }

  def error(line)
    assert_raises(Options::Error) { resolve(line) }.message
  end

  # What bin/citron passed on before it read a table, recorded from it.
  def test_command_lines_mean_what_they_always_did
    draft = GGUF_FILE
    {
      '--listen --model M' => {},
      # Two cards with four slots each.
      "--listen 2001 --gpu 1,2 --parallel 4 --context-size 680000 --model M --draft #{draft} --cache-size 40960 --cache-sessions 16 " \
      '--pin-prefixes 8 --stable-prefill --batch-speculate --cache-disk DIR --cache-disk-size 65536 --cache-disk-ttl 24 --request-log DIR' =>
        {host: '127.0.0.1', port: 2001, gpu_index: [1, 2], parallel: 4, context_size: 680_000, draft: draft, cache_ram: 40_960, cache_sessions: 16,
         pin_prefixes: 8, stable_prefill: true, batch_speculate: true, cache_disk: 'DIR', cache_disk_mib: 65_536, cache_disk_ttl: 24.0, request_log: 'DIR'},
      "--listen 0.0.0.0:9000 --model M --looped A --loop-on-request --no-loop-draft --draft #{draft} --parallel 4 --context-size 680000" =>
        {host: '0.0.0.0', port: 9000, looped: 'A', loop_context: 65_536, loop_draft: false, draft: draft, parallel: 4, context_size: 680_000},
      '--listen [::1]:9000 --model M --gpu 0 --stable-prefill 512 --loop-on-request 32768 --looped A --langfix --no-batch-decode --slot-quantum 64' =>
        {host: '::1', port: 9000, gpu_index: 0, stable_prefill: 512, loop_context: 32_768, looped: 'A', langfix: true, batch_decode: false, quantum: 64},
      '--listen --model M --cache-storage file --cache-size 0 --cache-size-max 100 --no-share-prefixes --no-stable-header --cache-disk-overflow 2 ' \
      '--cache-disk-save-seconds 3 --shutdown-grace 1 --no-cache-sync --request-log-hours 2 --queue-depth 0 --model-id x --draft-batch-min 3 ' \
      '--draft-batch-adapt --stable-prefill-draft-window' =>
        {cache_storage: :file, cache_ram: 0, cache_limit: 100, share_prefixes: false, stable_header: false, cache_disk_overflow: 2.0, cache_disk_save: 3.0,
         shutdown_grace: 1.0, cache_sync: false, request_log_hours: 2.0, queue_depth: 0, model_id: 'x', draft_batch_min: 3, draft_batch_adapt: true,
         stable_draft_window: true},
      '--listen --model M --reasoning low --reasoning-temperature 0.9 --top-p 0.9 --top-k 5 --min-p 0.1 --presence-penalty -1 --repetition-penalty 1.2 ' \
      '--seed 0x10 --max-output-tokens 1_000' =>
        {reasoning: 'low', reasoning_temperature: 0.9, top_p: 0.9, top_k: 5, min_p: 0.1, presence_penalty: -1.0, repetition_penalty: 1.2, seed: 16,
         max_output_tokens: 1000},
      # Shortened names, = and the last of several.
      '--listen=99 --mode=M --para 2 --parallel 3 --stable-prefill 512 --stable-prefill' => {host: '127.0.0.1', port: 99, parallel: 3, stable_prefill: true}
    }.each do |line, options|
      expected = ['M', PLAIN.merge(max_output_tokens: nil, **options)]
      assert_equal expected, resolve(line).check!.server_arguments, line
    end
  end

  def test_generation_from_stdin_gets_what_it_always_did
    line = '--model M --draft D --context-size 8192 --dflash2-width 4 --no-dflash2-adaptive --prefill-batch 512 --raw-prompt ' \
           '--max-output-tokens 10 --seed 3 --temperature 0 --repetition-penaly 1.1'
    expected = ['M', 10, PLAIN.merge(context_size: 8192, draft: 'D', dflash2_width: 4, dflash2_adaptive: false, prefill_batch: 512, raw_prompt: true,
                                     seed: 3, temperature: 0.0, repetition_penalty: 1.1)]
    assert_equal expected, resolve(line).check!.generation_arguments
  end

  # The first options, and the beginnings that OptionParser took for them. If a
  # new option takes one of those away, it belongs in Options::SHORT.
  BEFORE = %w[batch-decode batch-speculate cache-disk cache-disk-overflow cache-disk-save-seconds cache-disk-size cache-disk-ttl
              cache-sessions cache-size cache-size-max cache-storage cache-sync context-size dflash2-adaptive dflash2-confidence
              dflash2-width draft draft-batch-adapt draft-batch-min gpu langfix listen loop-draft loop-on-request looped max-output-tokens
              min-p mmproj model model-id no-batch-decode no-batch-speculate no-cache-sync no-dflash2-adaptive no-draft-batch-adapt
              no-loop-draft no-share-prefixes no-stable-header no-stable-prefill-draft-window parallel pin-prefixes prefill-batch
              presence-penalty queue-depth raw-prompt reasoning reasoning-temperature repetition-penalty repetition-penaly request-log
              request-log-hours seed share-prefixes shutdown-grace slot-quantum stable-header stable-prefill stable-prefill-draft-window
              temperature top-k top-p].freeze

  # Two that nobody should guess the meaning of: --no-cache-sync and
  # --no-draft-batch-adapt.
  SHARED = /\Ano-(c|dr)/

  def test_short_forms_still_work
    tried = 0
    BEFORE.each do |name|
      option = Options::BY_NAME[name.delete_prefix('no-')] || Options::BY_NAME.fetch(name.sub('penaly', 'penalty'))
      value = {'gpu' => '1', 'reasoning' => 'low', 'cache-storage' => 'ram', 'stable-prefill' => '512', 'mmproj' => __FILE__}.fetch(option.name, '3')
      (3..name.size).each do |size|
        short = name[0, size]
        next if short != name && short.match?(SHARED)
        next unless short == name || BEFORE.one? { |other| other.start_with?(short) }
        given = Options.parse(["--#{short}", *(value if option.valued?)])
        assert_equal [option.name], given.keys, "--#{short}"
        tried += 1
      end
    end
    assert_operator tried, :>, 350
    refute_match(/--(lis|list|slot|con)\b(?!-)/, Options.help)
  end

  def test_listen_said_twice_keeps_its_endpoint
    ['--listen 2001 --model M --listen', '--listen --model M --listen 2001'].each { |line| assert_equal ['127.0.0.1', 2001], resolve(line)['listen'], line }
    assert_equal ['127.0.0.1', 8080], resolve('--listen --model M --listen')['listen']
  end

  def test_mistakes_on_the_command_line
    ['--listen 70000', '--listen a:b', '--gpu 1,1', '--gpu 1,', '--stable-prefill 100', '--loop-on-request 0', '--cache-sessions 0', '--context-size 0',
     '--mmproj /nope', '--bogus', '--parallel', '--reasoning loud', '--slots 0', '--slots 4x', '--slots x4', '--slots 1=4,1=5', 'extra'].each do |line|
      assert_raises(OptionParser::ParseError, line) { resolve("--model M #{line}") }
    end
    e = assert_raises(OptionParser::ParseError) { resolve('--slot-quantum 0') }
    assert_equal 'invalid argument: --slot-quantum slot-quantum must be positive', e.message
    {'--listen' => /--model PATH/, '--model M --parallel 2' => /Server options require --listen/, '--model M --gpu 1,2' => /list of GPUs requires/,
     '--listen --model M --raw-prompt' => /Stdin generation options/, '--listen --model M --draft /nope' => /draft file not found/}.each do |line, message|
      e = assert_raises(Options::Usage, line) { resolve(line).check! }
      assert_match message, e.message
      assert_equal 1, e.status
    end
  end

  # Where the table names a default, it is the one that applies.
  def test_the_defaults_are_the_servers_own
    source = File.read(File.expand_path('../lib/citron/server/boot.rb', __dir__))
    keywords = source[/def initialize\((path, .*?)\*\*sampling_options\)/m, 1].scan(/(\w+): ([\w:.]+|'\w+')/).to_h { |name, text| [name.to_sym, eval("module ::Citron; class Server; #{text}; end; end")] }
    table = Options::TABLE.select { |option| option.to == :server }
    assert_operator table.size, :>, 25
    table.each do |option|
      assert keywords.key?(option.key), "Server.new takes no #{option.key}"
      own = keywords[option.key]
      next assert_nil(own, option.name) if option.default.respond_to?(:call)
      assert_equal option.default || false, own || false, option.name
    end
    one, two = resolve(''), resolve('--gpu 1,2')
    assert_equal [Server::DEFAULT_CACHE_MIB]*2, [one['cache-size'], one['cache-size-max']]
    assert_equal [Server::DEFAULT_MULTI_GPU_CACHE_MIB, Server::DEFAULT_MULTI_GPU_CACHE_LIMIT_MIB], [two['cache-size'], two['cache-size-max']]
    assert_equal 40_960, resolve('--gpu 1,2 --cache-size 40960')['cache-size-max']
    assert_equal Server::DEFAULT_LOOP_CONTEXT, Options::BY_NAME['loop-on-request'].bare
    [%w[high], %w[off]].each do |effort,|
      sampling, config = Sampling.new(reasoning: effort), resolve("--reasoning #{effort}")
      %w[temperature top-p top-k min-p presence-penalty repetition-penalty].each do |name|
        assert_equal sampling.public_send(name.tr('-', '_')), config[name], "#{name} with reasoning #{effort}"
      end
    end
  end

  def test_a_flag_beats_the_file_which_beats_the_preset
    text = "preset: agents-12\nqueue-depth: 3\ncache-size: 100\nslot-quantum: 16\n"
    config = file(text, '--listen --gpu 1,2 --slot-quantum 8')
    assert_equal [8, :flag], [config['slot-quantum'], config.source('slot-quantum')]
    assert_equal [3, :file], [config['queue-depth'], config.source('queue-depth')]
    assert_equal [6, :preset], [config.slots, config.source('slots')]
    assert_equal [5.0, :default], [config['shutdown-grace'].to_f, config.source('shutdown-grace')]
    assert_equal 4, file(text, '--preset agents-8').slots
    assert_equal 7, file("slots: 7\n", '--preset agents-8').slots
    # What a preset implies: a queue and sessions that follow the slots.
    config = resolve('--gpu 1,2 --preset agents-16')
    assert_equal [8, 85_000, 680_000, 32, 16], [config.slots, config.slot_context, config.context_size, config['queue-depth'], config['cache-sessions']]
    assert_equal [2, 4], resolve('--preset long').then { |c| [c['queue-depth'], c['cache-sessions']] }
    assert_equal [8, 4], resolve('--slots 8').then { |c| [c['queue-depth'], c['cache-sessions']] }
  end

  def test_every_built_in_preset
    shapes = {'agents-8' => [4, 170_000], 'agents-12' => [6, 113_000], 'agents-16' => [8, 85_000], 'agents-16-wide' => [8, 100_000], 'long' => [1, 262_144]}
    assert_equal shapes, (Presets::BUILT_IN.keys - ['mixed']).to_h { |name| resolve("--preset #{name}").then { |c| [name, [c.slots, c.slot_context]] } }
    assert_equal({parallel: 4, queue_depth: 8, cache_sessions: 8, loop_context: 65_536},
                 resolve('--listen --model M --looped A --preset agents-8+loop').server_arguments.last.slice(:parallel, :queue_depth, :cache_sessions, :loop_context))
    assert_match(/add --looped/, assert_raises(Options::Error) { resolve('--listen --model M --preset agents-8+loop').check! }.message)
    assert_match(/unknown preset 'agents8'.*'agents-8'/, error('--preset agents8'))
    assert_match(/only \+loop/, error('--preset agents-8+fast'))
  end

  def test_slots_and_their_context
    shape = ->(line) { resolve(line).then { |c| [c.slots, c.slot_context, c.context_size] } }
    assert_equal [4, 65_536, 262_144], shape['--slots 4']
    assert_equal shape['--slots 4'], shape['--parallel 4']
    assert_equal [4, 170_000, 680_000], shape['--slots 4x170000']
    assert_equal shape['--slots 4x170000'], shape['--slots 4 --slot-context 170000']
    assert_equal shape['--slots 4x170000'], shape['--parallel 4 --context-size 680000']
    # Whoever comes first decides which of the two contexts counts.
    assert_equal [4, 25_000, 100_000], shape['--preset agents-8 --context-size 100000']
    assert_equal [2, 170_000, 340_000], shape['--preset agents-8 --slots 2']
    assert_equal [4, 1000, 4000], file("context-size: 680000\nslots: 4\n", '--slot-context 1000').then { |c| [c.slots, c.slot_context, c.context_size] }
    assert_match(/not both/, error('--slot-context 5 --context-size 5'))
    assert_match(/not both/, error('--slots 4 --parallel 4'))
    assert_match(/leave out --context-size/, error('--slots 4x5 --context-size 20'))
    assert_equal({1 => Options::Slots.new(4, 170_000), 2 => Options::Slots.new(8, 85_000)}, Options.parse_slots('1=4x170000,2=8x85000'))
    assert_raises(Options::Error) { resolve('--listen --model M --slots 5 --context-size 4').check! }
  end

  def test_every_gpu_may_have_its_own_slots
    shapes = ->(config) { config.shapes.map { |s| [s.gpu, s.count, s.context, s.size] } }
    mixed = [[1, 4, 170_000, 680_000], [2, 8, 85_000, 680_000]]
    ['--gpu 1,2 --slots 1=4x170000,2=8x85000', '--gpu 1,2 --slots 2=8x85000,1=4x170000', '--gpu 1,2 --slots 4x170000,8x85000',
     '--gpu 1,2 --slots 4,8 --context-size 680000', '--gpu 1,2 --preset mixed'].each { |line| assert_equal mixed, shapes[resolve(line)], line }
    config = resolve('--listen --model M --gpu 1,2 --preset mixed')
    assert_equal({parallel: [4, 8], context_size: [680_000]*2, queue_depth: 24, cache_sessions: 12},
                 config.check!.server_arguments.last.slice(:parallel, :context_size, :queue_depth, :cache_sessions))
    assert_equal ['1=4x170000,2=8x85000', [170_000, 85_000], :preset], [*config.to_h.values_at('slots', 'slot-context'), config.source('slots')]
    assert_match(/^  slots +1=4x170000,2=8x85000 +preset$/, config.table)
    # The last shape of a list goes to the GPUs after it as well.
    assert_equal [4, 8, 8], resolve('--gpu 1,2,3 --preset mixed').slots
    # Alike after all: as if given once.
    assert_equal({parallel: 4, context_size: 40_000}, resolve('--listen --model M --gpu 1,2 --slots 1=4x10000,2=4x10000').server_arguments.last.slice(:parallel, :context_size))
    # A GPU that a flag leaves out keeps what the file says of it.
    text = "gpu: 1,2\nslots: 4x170000\ngpus:\n  2:\n    slots: 8x85000\n  7: {slots: 1}\n"
    assert_equal mixed, shapes[file(text)]
    assert_equal [[1, 4, 170_000, 680_000], [2, 6, 1000, 6000]], shapes[file(text, '--slots 2=6x1000')]
    assert_equal [[1, 2, 5000, 10_000], [2, 2, 5000, 10_000]], shapes[file(text, '--slots 2x5000')]
    assert_equal [[1, 4, 170_000, 680_000]], shapes[file(text, '--gpu 1')]
    assert_equal mixed, shapes[file("gpu: 1,2\ngpus:\n  1: {slots: 4, slot-context: 170000}\n  2: {slots: 8, context-size: 680000}\n")]
    assert_equal [4, :file], file("gpu: 1,2\ngpus:\n  1: {slots: 4x9000}\n  2: {slots: 4x9000}\n").then { |c| [c.server_arguments.last[:parallel], c.source('slots')] }
    {'--gpu 1,2 --slots 1=4' => /GPU 2 has no slots/, '--gpu 1,2 --slots 1=4,3=4,2=1' => /names GPU 3, which --gpu does not/, '--slots 1=4' => /names GPU 1/,
     '--gpu 1 --preset mixed' => /is for 2 GPUs, and --gpu names 1/, '--gpu 1,2 --slots 1=4x5,2=4 --context-size 9' => /leave out --context-size/}.each do |line, message|
      assert_match message, error(line)
    end
    # Where there is no GPU to name.
    assert_equal 4, resolve('--gpu all --preset mixed --print-config').slots
    assert_raises(OptionParser::ParseError) { resolve('--slots 4x170000,') }
  end

  def test_auto_stands_for_one_number
    assert resolve('--slots 4 --slot-context auto').auto?
    assert resolve('--slots auto --slot-context 85000').auto?
    # Another layer's number is as good.
    assert_equal [:auto, 170_000], resolve('--preset agents-8 --slots auto').then { |c| [c.slots, c.slot_context] }
    refute resolve('--preset agents-8 --slot-context 9000').auto?
    assert_match(/nothing to go by/, error('--slots auto --slot-context auto'))
    assert_match(/needs --slot-context/, error('--slots auto'))
    assert_match(/needs --slot-context/, error('--slots auto --context-size 5000'))
    assert_match(/requires --listen/, assert_raises(Options::Usage) { resolve('--model M --slot-context auto').check! }.message)
    filled = resolve('--gpu 1,2 --preset agents-8 --slots auto').then { |c| c.with_shapes(c.shapes.map { |s| s.dup.tap { |n| n.count, n.size = 6, 1_020_000 } }) }
    assert_equal [6, 1_020_000, 24, 12, :flag], [filled['slots'], filled['context-size'], filled['queue-depth'], filled['cache-sessions'], filled.source('slots')]
  end

  def test_the_admin_token_is_not_shown
    config = resolve('--listen --model M --admin-token hunter2')
    assert_equal 'hunter2', config.server_arguments.last[:admin_token]
    refute_match(/hunter2/, config.table + config.to_h.to_s)
    assert_raises(OptionParser::ParseError) { resolve("--admin-token 'a b'") }
  end

  def test_a_config_file_reads_values_as_flags_do
    # YAML by itself makes 12 of 1,2 and false of off.
    config = file("listen: 0.0.0.0:8080\nmodel: ~/target.gguf\ngpu: 1,2\nreasoning: off\nstable-prefill: true\nbatch-decode: no\nseed: 0x10\n")
    model, options = config.server_arguments
    assert_equal File.join(Dir.home, 'target.gguf'), model
    assert_equal({host: '0.0.0.0', port: 8080, gpu_index: [1, 2], reasoning: 'off', stable_prefill: true, batch_decode: false, seed: 16},
                 options.slice(:host, :port, :gpu_index, :reasoning, :stable_prefill, :batch_decode, :seed))
    json = file('{"listen": 9000, "gpu": [1, 2], "model": "m"}')
    assert_equal [[1, 2], 9000], json.server_arguments.last.values_at(:gpu_index, :port)
    assert_empty file("# nothing\n").sources.except('config')
  end

  def test_an_option_without_its_value_takes_the_one_below
    text = "listen: 0.0.0.0:8080\nstable-prefill: 512\nloop-on-request: false\n"
    options = file(text, '--model M --listen --stable-prefill').server_arguments.last
    assert_equal ['0.0.0.0', 8080, 512], options.values_at(:host, :port, :stable_prefill)
    refute options.key?(:loop_context)
    assert_equal true, file("stable-prefill: false\n", '--listen --model M --stable-prefill').server_arguments.last[:stable_prefill]
    refute file("listen: no\n").listen?
  end

  def test_presets_of_a_config_file
    text = "looped: A\npresets:\n  night:\n    slots: 8x90000\n    pin-prefixes: 4\n"
    config = file(text, '--preset night+loop')
    assert_equal [8, 90_000, 4, 65_536], [config.slots, config.slot_context, config['pin-prefixes'], config['loop-on-request']]
    assert_equal 'night+loop', config.preset
    assert_match(/built-in/, assert_raises(Options::Error) { file("presets:\n  long:\n    slots: 2\n") }.message)
    assert_match(/cannot name another/, assert_raises(Options::Error) { file("presets:\n  a:\n    preset: long\n") }.message)
  end

  def test_mistakes_in_a_config_file_name_their_line
    {"seed: 1\nparalel: 4\n" => /:2: unknown setting 'paralel'. Did you mean 'parallel'\?/,
     "no-batch-decode: true\n" => /:1: .*Write batch-decode: false/,
     "gpus:\n  1:\n    slots: 4\n    seed: 1\n" => /:4: a GPU of its own takes slots, slot-context, context-size, not seed/,
     "gpus:\n  first: {slots: 4}\n" => /:2: expected a GPU index, not 'first'/, "gpus:\n  1: {slots: '4,8'}\n" => /:2: GPU 1 takes one shape/,
     "gpus:\n  1: {slots: 4x5, context-size: 9}\n" => /leave out --context-size/,
     "model:\n" => /:1: model has no value/, "slots: 0\n" => /:1: slots: 0 is not a valid value \(expected N/,
     "langfix: 5\n" => /langfix takes true or false/, "seed: x\n" => /seed: x is not/, "slots: [1, 2]\n" => /takes one value/,
     "seed: 1\nseed: 2\n" => /:2: seed is there twice/, "print-config: true\n" => /belongs on the command line/,
     "a: [\n" => /flow node/, "- 1\n" => /expected settings/, "model: *x\n" => /takes one value|alias/, "--- 1\n--- 2\n" => /one YAML document/}.each do |text, message|
      e = assert_raises(Options::Error, text) { file(text) }
      assert_match message, e.message
      assert_equal 78, e.status
    end
    assert_empty file("gpus: {}\npresets:\n").sources.except('config')
    assert_match(/cannot read the config file/, error('--config /nope'))
  end

  def test_gpu_all_takes_every_card_by_its_link
    gpu = ->(index, type: :discrete, usable: true) { {index: index, name: 'GPU', type: type, usable: usable, preferred: false, pci: nil} }
    choose = ->(*list) { Options.resolve(%w[--gpu all], devices: -> { list }).gpus }
    assert_equal [1, 2], choose[gpu[0, type: :integrated], gpu[1], gpu[2], gpu[3, usable: false]]
    assert_equal [0], choose[gpu[0, type: :integrated]]
    assert_match(/found no RDNA3/, error('--gpu all'))
    assert_equal [:all], resolve('--gpu all --print-config').gpus
    assert resolve('--gpu all --list-gpus')['list-gpus']
  end

  def test_props_show_no_directories
    config = resolve('--listen --model /home/me/models/M.gguf --request-log /var/log/citron --pin-prefixes 8')
    assert_equal ['M.gguf', 'citron', 8, '127.0.0.1:8080', nil], config.to_h.values_at('model', 'request-log', 'pin-prefixes', 'listen', 'cache-disk')
    assert_equal({'model' => :flag, 'request-log' => :flag, 'pin-prefixes' => :flag, 'listen' => :flag}, config.sources)
    refute_match %r{/home|/var}, config.to_h.to_s
  end

  def test_help_and_the_list_of_options
    long = Options.help.lines.map(&:chomp).select { |line| line.size > 100 }
    assert_empty long, 'keep help short, and put the rest under more'
    Options::TABLE.each { |option| assert_includes Options.help, option.spellings.first }
    assert_equal Options.markdown, File.read(File.expand_path('../docs/options.md', __dir__), encoding: 'UTF-8'), 'run rake docs'
  end
end
