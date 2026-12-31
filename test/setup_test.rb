require 'minitest/autorun'
require 'open3'
require_relative 'support/recorded_gpu'
require_relative 'support/server_rig'
require_relative '../lib/citron/setup'

class SetupTest < Minitest::Test
  include Citron
  GIB = 1024**3
  BIN = File.expand_path('../bin/citron', __dir__)

  MODEL = RecordedGpu.model.tap do |model|
    model.metadata.merge!('general.file_type'=>23, 'general.architecture'=>'qwen4exp')
    %w[gate down].each { |name| model.tensors.fetch("blk.0.ffn_#{name}_exps.weight") }
  end

  def gpu(index, free: 24, heap: 24, usable: true)
    {index: index, name: "Card #{index}", type: :discrete, usable: usable, preferred: index == 1, heap: heap*GIB, budget: (free*GIB).to_i, usage: 0, pci: nil}
  end

  # A Setup whose plans come from the layout code, without build/iq-tables.bin.
  def with_setup(line, *gpus, model: MODEL)
    binread = File.method(:binread)
    File.stub(:binread, ->(path, *rest) { path.to_s.end_with?('iq-tables.bin') ? "\0"*65_536 : binread.call(path, *rest) }) do
      yield Setup.new(Options.resolve("--model M #{line}".split, devices: -> { gpus }), devices: gpus, model: model)
    end
  end

  def test_the_settings_in_a_sentence
    {'--gpu 1,2 --slots 4x170000 --cache-size 40960' => '2 GPUs x 4 slots = 8 requests, up to 170,000 tokens each; queue 8; cache 40 GiB',
     '--gpu 1,2 --preset agents-12' => '2 GPUs x 6 slots = 12 requests, up to 113,000 tokens each; queue 24; cache 10 to 20 GiB',
     '' => '1 GPU x 1 slot = 1 request, up to 262,144 tokens; queue 8; cache 8 GiB'}.each do |line, sentence|
      with_setup(line) { |s| assert_equal sentence, s.sentence }
    end
  end

  def test_print_config_plans_a_preset
    with_setup('--print-config --preset agents-12') do |s|
      assert_match(/^  KV cache, 6 x 113,000 tokens +7\.27$/, s.report)
      assert_match(/^  Total +20\.\d\d\nNo GPU found: budget not checked\z/, s.report)
      assert s.fits?
      assert_nil s.problem
      assert_equal [{gpu: nil, slots: 6, context: 678_000, available: nil}], s.to_a.map { |plan| plan.slice(:gpu, :slots, :context, :available) }
      assert_equal s.plan.total, s.to_a.first[:total]
    end
  end

  def test_a_plan_that_fits
    with_setup('--listen --gpu 1,2 --slots 4x170000 --vram-reserve 1024', gpu(1), gpu(2, free: 23.5)) do |s|
      assert s.fits?
      assert_nil s.refusal
      assert_match(/^GPU 1 \(Card 1\): 24\.00 GiB free less 1,024 MiB in reserve, 2\.\d\d left$/, s.report)
      assert_equal [1, 2], s.to_a.map { |plan| plan[:gpu] }
      assert_equal 23*GIB, s.to_a.first[:available]
      JSON.generate(s.to_a)
    end
    # The GPU that serves if none is named.
    with_setup('--listen', gpu(0), gpu(1)) { |s| assert_equal [1], s.gpus.map(&:index) }
    with_setup('--listen --gpu 5', gpu(0), gpu(1)) { |s| assert_match(/GPU 5 is not an RDNA3 Radeon that Vulkan lists/, s.report) }
  end

  def test_a_plan_that_no_card_could_hold_names_what_would_help
    fits = with_setup('--listen --gpu 1,2 --slots 8x170000', gpu(1), gpu(2)) do |s|
      text = s.refusal
      assert_match(/\AThe settings need 28\.\d\d GiB on GPU 1 \(Card 1\), which has 24\.00 GiB for them\.$/, text)
      refute_match(/Other programs/, text)
      assert_match(/fewer tokens: 1\.07 GiB less for each 100,000; --slot-context (\d+) fits$/, text)
      assert_match(/--slots 7 with the same --context-size: 0\.\d\d GiB less/, text)
      refute_match(/--draft|--loop/, text)
      text[/--slot-context (\d+)/, 1].to_i
    end
    with_setup("--listen --slots 8x#{fits}", gpu(1)) { |s| assert s.fits? }
    with_setup("--listen --slots 8x#{fits+2000}", gpu(1)) { |s| refute s.fits? }
    with_setup('--listen --slots 8x170000 --no-vram-check', gpu(1)) do |s|
      assert_nil s.refusal
      refute s.fits?
    end
  end

  def test_gpus_with_slots_of_their_own_have_plans_of_their_own
    with_setup('--listen --gpu 1,2 --preset mixed --cache-size 40960', gpu(1), gpu(2)) do |s|
      assert_equal '2 GPUs with 4 + 8 slots = 12 requests, up to 170,000 and 85,000 tokens each; queue 24; cache 40 GiB', s.sentence
      assert_match(/^Memory plan for GPU 1, GiB\n  Weights .*^  KV cache, 4 x 170,000 tokens .*^Memory plan for GPU 2, GiB\n.*^  KV cache, 8 x 85,000 tokens /m, s.report)
      assert_match(/^GPU 1 \(Card 1\): .* left\nGPU 2 \(Card 2\): .* left\z/, s.report)
      assert_equal [[1, 4, 680_000], [2, 8, 680_000]], s.to_a.map { |plan| plan.values_at(:gpu, :slots, :context) }
      assert_operator s.to_a[1][:total], :>, s.to_a[0][:total]
    end
    with_setup('--listen --gpu 1,2 --slots 4x170000,8x170000', gpu(1), gpu(2)) do |s|
      assert_match(/\AThe settings need 28\.\d\d GiB on GPU 2/, s.refusal)
      assert_match(/; 8x\d+ fits$/, s.refusal)
    end
  end

  # What plans of the real layout come to (to 0.05 GiB), at once.
  def quick_plans(&)
    plan = lambda do |_, slots:, context:, **|
      Plan.new(slots: slots, context: context, weights: (13.23*GIB).to_i, kv: context*11_521, state: (0.121*GIB*slots).to_i, scratch: 0, head: 0, drafter: 0, loop: 0)
    end
    Plan.stub(:for, plan, &)
  end

  def test_auto_fills_in_what_fits = quick_plans { check_auto }

  def test_auto_plans_with_the_real_layout
    with_setup('--listen --gpu 1 --slots auto --slot-context 170000', gpu(1)) do |s|
      assert_equal 5, s.config.slots
      assert_operator s.plan.total, :<=, 23.5*GIB
    end
  end

  def check_auto
    total = ->(line) { with_setup("--listen --gpu 1 --slots #{line}", gpu(1)) { |s| s.plan.total } }
    context = with_setup('--listen --gpu 1,2 --slots 6 --slot-context auto', gpu(1), gpu(2, free: 23)) do |s|
      assert_equal [6, 0], [s.config.slots, s.config.slot_context % 1000]
      # Both cards get what the fuller one has room for.
      assert_operator s.plan.total, :<=, 22.5*GIB
      assert_match(/^auto leaves 512 MiB free/, s.report)
      assert_equal 6*s.config.slot_context, s.config.server_arguments.last[:context_size]
      s.config.to_h['slot-context']
    end
    assert_operator total["6x#{context+1000}"], :>, 22.5*GIB
    slots = with_setup('--listen --gpu 1 --slots auto --slot-context 150000 --vram-reserve 100', gpu(1)) do |s|
      refute_match(/auto leaves/, s.report)
      assert_operator s.plan.total, :<=, 24*GIB-100*1024**2
      s.config.slots
    end
    assert_includes 4..6, slots
    assert_operator total["#{slots+1}x150000"], :>, 24*GIB-100*1024**2
    # As long as the model takes, and no more slots than a step has rows.
    model = MODEL.dup.tap { |m| m.metadata = MODEL.metadata.merge('qwen4exp.context_length'=>262_144) }
    with_setup('--listen --gpu 1 --slot-context auto', gpu(1), model: model) { |s| assert_equal [1, 262_144], [s.config.slots, s.config.slot_context] }
    with_setup('--listen --gpu 1 --slots auto --slot-context 8000', gpu(1)) { |s| assert_equal 8, s.config.slots }
    # A smaller card gets less.
    with_setup('--listen --gpu 1,2 --slots 2 --slot-context auto', gpu(1), gpu(2, free: 16, heap: 16)) do |s|
      assert_operator s.config.slot_context[0], :>, s.config.slot_context[1]
      assert_operator s.plans[1].total, :<=, 15.5*GIB
    end
  end

  def test_auto_without_room_or_a_gpu
    {'--listen --gpu 1 --slots 4 --slot-context auto' => [[], /auto needs a GPU to size against/],
     '--listen --gpu 1 --slots auto --slot-context 100000' => [[gpu(1, free: 13)], /no slot of 100,000 tokens that fits for GPU 1 \(Card 1\): 12\.50 GiB are free/]}.each do |line, (gpus, message)|
      assert_match(message, assert_raises(Options::Error) { with_setup(line, *gpus) { |_| flunk } }.message)
    end
  end

  # A GPU that others use for now is left out, as when its load fails.
  def test_one_busy_card_does_not_stop_the_others
    line = '--listen --gpu 1,2 --slots 4x170000'
    with_setup(line, gpu(1), gpu(2, free: 10)) do |s|
      assert_nil s.refusal
      refute s.fits?
      assert_match(/^GPU 2 .* too little: the model will not load$/, s.report)
    end
    with_setup(line, gpu(1, free: 12), gpu(2, free: 10)) { |s| assert_match(/on GPU 2.*\nOther programs hold 14\.00 GiB of it\./, s.refusal) }
    # A card that is too small stays so.
    with_setup(line, gpu(1), gpu(2, free: 16, heap: 16)) { |s| assert_match(/on GPU 2/, s.refusal) }
  end

  # The extension is there, but the driver leaves the number out.
  def test_a_budget_of_zero_is_no_budget
    line = '--listen --gpu 1,2 --slots 4x170000'
    silent = ->(index, heap) { gpu(index, heap: heap).merge(budget: 0) }
    with_setup(line, silent.(1, 24), silent.(2, 24)) { |s| assert_equal [nil, true], [s.refusal, s.fits?] }
    with_setup(line, silent.(1, 12), silent.(2, 12)) { |s| assert_match(/which has 12\.00 GiB for them/, s.refusal) }
    assert_equal [24*GIB, nil], [Citron::Devices.available(silent.(1, 24)), Citron::Devices.used(silent.(1, 24))]
  end

  def test_the_server_starts_where_there_is_no_plan
    with_setup('--listen', gpu(1), model: Struct.new(:metadata).new({'general.architecture' => 'other'})) do |s|
      assert_nil s.refusal
      refute s.fits?
      assert_match(/No memory plan: expected a qwen4exp checkpoint/, s.report)
      assert_empty s.to_a
    end
  end

  def test_the_server_shows_its_settings
    config = Options.resolve(%w[--listen --model /models/M.gguf --parallel 2 --context-size 8192])
    _, options = config.server_arguments
    ServerRig.open(**options.slice(:parallel, :context_size), config: {values: config.to_h, given: config.sources}, plan: [{gpu: 1, total: 5}], banner: 'Two slots.') do |rig|
      props = rig.get('/props').json
      assert_equal [2, 4096, 'M.gguf', nil], props.dig('citron', 'config').values_at('slots', 'slot-context', 'model', 'cache-disk')
      assert_equal({'model' => 'flag', 'slots' => 'flag', 'context-size' => 'flag', 'slot-context' => 'flag', 'listen' => 'flag'}, props.dig('citron', 'config_given'))
      assert_equal [{'gpu' => 1, 'total' => 5}], props.dig('citron', 'plan')
      # What it says is what the server does.
      assert_equal [2, 4096], [props['total_slots'], props.dig('default_generation_settings', 'n_ctx')]
      assert_match(/^Two slots\.$/, rig.log)
    end
    ServerRig.open { |rig| refute rig.get('/props').json['citron'].key?('config') }
  end

  def run_citron(*arguments) = Open3.capture3(RbConfig.ruby, BIN, *arguments)

  def test_the_command
    out, _, status = run_citron('--print-config', '--model', ServerRig::VOCAB, '--preset', 'agents-12')
    assert_match(/^  slots +6 +preset$/, out)
    assert_match(/^  queue-depth +12 +preset$/, out)
    assert_match(/expected a qwen4exp checkpoint/, out)
    assert_equal 78, status.exitstatus
    out, _, status = run_citron('--list-gpus')
    assert_match(/\A(GPU +Name|No GPU found)/, out)
    assert status.success?
    {%w[--preset nope] => 78, %w[--config /nope] => 78, %w[--listen] => 1, %w[--bogus] => 1}.each do |arguments, code|
      _, err, status = run_citron(*arguments)
      assert_equal code, status.exitstatus, err
      refute_match(/\.rb:\d+/, err)
    end
    out, _, status = run_citron('--help')
    assert_equal [true, Options.help], [status.success?, out]
  end
end
