require 'digest'
require 'fileutils'
require 'tmpdir'
require_relative 'dashboard_history'
require_relative 'demo_engine'
require_relative 'server_rig'

# The whole server over two stand-in cards of four slots each, with a day of
# history and clients that go on asking, to look at the dashboard without a GPU
# or a model:
#
#   rake dashboard_demo                          # then open the address it prints
#   rake dashboard_demo PORT=9000 SCENARIO=full
#
# GET /demo/NAME changes the scenario of the running server and leads back to
# the dashboard. test/dashboard_page_test.rb uses the same server without the
# clients.
class DashboardDemo
  Scenario = Struct.new(:help, :clients, :pause)
  SCENARIOS = {
    'healthy' => Scenario.new('both cards serve, five agents at work', 5, 0.4..4.0),
    'quiet' => Scenario.new('hardly anything runs', 1, 5.0..14.0),
    'full' => Scenario.new('more agents than slots: requests wait, and some are refused', 19, 0.0..0.3),
    'failed' => Scenario.new('the second card loses its memory to another program and goes out of service', 6, 0.2..1.0),
    'drained' => Scenario.new('the second card was taken out of service', 4, 0.2..1.0),
    'stopping' => Scenario.new('the server shuts down: it finishes for up to 60 seconds, and is gone', 9, 0.0..0.3)
  }.freeze
  # Only at the start: SCENARIO=loading or SCENARIO=empty.
  AT_START = {'loading' => Scenario.new('the second card still loads, for a minute', 3, 0.2..1.0),
              'empty' => Scenario.new('a server that has just started, without a request yet', 0, 1.0..1.0)}.freeze
  GPUS = [1, 2].freeze
  PCI = {1 => '0000:03:00.0', 2 => '0000:0a:00.0'}.freeze
  FULL = 'GPU memory is full (another program may hold it)'

  attr_reader :rig, :scenario

  def initialize(scenario: 'healthy', traffic: true, history: true, hours: 24, **options)
    @scenario = {**SCENARIOS, **AT_START}.fetch(scenario) { raise ArgumentError, "no scenario #{scenario}; there are #{[*SCENARIOS.keys, *AT_START.keys].join(', ')}" }
    @name, @random = scenario, Random.new(1)
    @cards = CardFiles.new(PCI)
    setup = ->(engine) { engine.load_seconds = 60 if scenario == 'loading' && engine.index == 1 }
    @rig = ServerRig.new(engine: DemoEngine.method(:new), setup: setup, model_id: 'Qwen4-35B-A3B-GSQ-RCO', gpu_index: GPUS, **{parallel: 4, context_size: 680_000},
                         reasoning: 'low', queue_depth: 6, gpu_retry: 8, shutdown_grace: 60, config: settings, plan: plan,
                         retry_check: ->(_) { true }, **options)
    app.instance_variable_set(:@sysfs, Citron::GpuSysfs.new(root: @cards.root, devices: -> { PCI.map { |index, pci| {index: index, pci: pci, preferred: index == 1} } }))
    app.send(:read_hardware)
    DashboardHistory.new(Time.now.to_f-1, hours: hours).records.each { |record| app.request_log.add(record) } if history && scenario != 'empty'
    @clients = []
    switch(scenario) unless AT_START.key?(scenario)
    return unless traffic
    @rig.http.mount_proc('/demo') { |req, res| choose(req, res) }
    @keeper = Thread.new { keep_going }
  end

  def app = @rig.app
  def url = "http://127.0.0.1:#{@rig.port}"

  def switch(name)
    @scenario, @name = SCENARIOS.fetch(name), name
    second = app.send(:replicas).last
    broken = name == 'failed'
    @rig.engines.last.broken = broken ? Citron::GpuError.new(FULL) : nil
    call = ->(action) { @rig.post("/admin/gpus/#{GPUS.last}/#{action}", {}) }
    call.('drain') if name == 'drained'
    call.('resume') if name != 'drained' && !second.in_service? && !second.failed?
    @rig.stop if name == 'stopping'
  end

  def close
    @closed = true
    [@keeper, *@clients].compact.each(&:kill)
    @rig.close
    @cards.delete
  end

  private

  # The files that the kernel has for two cards: the second one sits in a slot
  # with four lanes and runs hotter.
  class CardFiles
    attr_reader :root

    def initialize(addresses)
      @root = Dir.mktmpdir('citron-demo')
      @cards = addresses.values.each_with_index.map do |address, i|
        # The card sits behind two bridges of its own, which report x16.
        real = File.join(@root, 'tree', "0000:00:0#{i+1}.0", "0000:0#{i+1}:00.0", address)
        FileUtils.mkdir_p(File.join(real, 'hwmon', "hwmon#{i}"))
        File.symlink(real, File.join(@root, address))
        lanes = i.zero? ? 16 : 4
        [File.dirname(File.dirname(real)), File.dirname(real), real].zip([lanes, 16, 16]) do |dir, width|
          put(dir, 'current_link_width' => width, 'max_link_width' => 16, 'current_link_speed' => '16.0 GT/s PCIe', 'max_link_speed' => '16.0 GT/s PCIe')
        end
        put(real, 'mem_info_vram_total' => 25_753_026_560)
        put(File.join(real, 'hwmon', "hwmon#{i}"), 'temp1_label' => 'edge', 'temp2_label' => 'junction', 'temp3_label' => 'mem', 'temp1_crit' => 100_000,
                                                   'temp2_crit' => 110_000, 'temp3_crit' => 108_000, 'power1_cap' => 339_000_000)
        real
      end
      update([0.8, 0.8])
    end

    # loads: how busy each card is, 0 to 1.
    def update(loads)
      @cards.each_with_index do |dir, i|
        load = loads[i]
        put(dir, 'mem_info_vram_used' => load ? 23_100_000_000 + 40_000_000*i : 1_310_000_000, 'gpu_busy_percent' => (99*[load.to_f*1.3, 1].min).round)
        heat = 38 + 27*load.to_f + 7*i
        put(File.join(dir, 'hwmon', "hwmon#{i}"), 'temp1_input' => (1000*heat).round, 'temp2_input' => (1000*(heat+15)).round, 'temp3_input' => (1000*(heat+9)).round,
            'power1_average' => (1e6*(62+255*load.to_f)).round, 'fan1_input' => (700+1500*load.to_f).round, 'freq1_input' => 2_480_000_000, 'freq2_input' => 1_249_000_000)
      end
    end

    def delete = FileUtils.remove_entry(@root)

    private

    def put(dir, files) = files.each { |name, value| File.write(File.join(dir, name), "#{value}\n") }
  end

  def settings
    values = {'model' => '/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf', 'draft' => '/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf', 'gpu' => '1,2', 'slots' => 4,
              'context-size' => 680_000, 'queue-depth' => 6, 'cache-size' => 40_960, 'cache-sessions' => 16, 'pin-prefixes' => 8, 'stable-prefill' => 2048, 'batch-speculate' => true,
              'request-log' => '/var/log/citron', 'request-log-hours' => 24, 'slot-quantum' => 32, 'batch-decode' => true, 'gpu-retry' => 8, 'listen' => '127.0.0.1:8080'}
    given = values.keys.first(12).to_h { |name| [name, 'command line'] }
    {values: values, given: given}
  end

  def plan
    GPUS.map { |gpu| {gpu: gpu, slots: 4, context: 680_000, weights: 14_120_000_000, kv: 6_800_000_000, state: 310_000_000, scratch: 520_000_000, head: 260_000_000, drafter: 1_460_000_000, loop: 0, total: 23_470_000_000, available: 24_900_000_000} }
  end

  def choose(req, res)
    name = req.path.delete_prefix('/demo').delete_prefix('/')
    return res.set_redirect(WEBrick::HTTPStatus::SeeOther, '/dashboard') if SCENARIOS.key?(name) && switch(name).then { true }
    res['Content-Type'] = 'text/plain'
    res.body = "Now: #{@name}. Open one of these to change it:\n\n#{SCENARIOS.map { |key, s| format("%-9s %s/demo/%-9s %s\n", key, url, key, s.help) }.join}"
  end

  # As many clients as the scenario has, and the sensors.
  def keep_going
    until @closed
      @clients.select!(&:alive?)
      (@scenario.clients-@clients.size).times { @clients << Thread.new { converse } }
      @cards.update(app.send(:replicas).map { |r| r.in_service? ? app.instance_variable_get(:@scheduler).active(r.index)/r.slots.to_f : nil })
      sleep 1
    end
  end

  # One agent: a conversation of a few turns, then the thread ends.
  def converse
    label = "run-#{@random.rand(300..312)}/#{%w[plan code code review test].sample(random: @random)}"
    key = Digest::SHA256.hexdigest("#{label}#{@random.rand}")
    size = @random.rand(16_000..60_000)
    @random.rand(4..16).times do
      break if @closed || @clients.count(&:alive?) > @scenario.clients
      sleep @random.rand(@scenario.pause)
      if @random.rand < 0.18
        _, cause, reason, part = DashboardHistory::MISSES.sample(random: @random)
        part &&= {index: 30, of: 52}.merge(part)
        DemoEngine.misses[key] = DemoEngine::Miss.new(cause, reason, part, cause == 'evicted' ? 1.0 : @random.rand(0.05..0.6))
      end
      tokens = DemoEngine.lengths[key] = @random.rand(120..700) + (@random.rand < 0.25 ? @random.rand(600..2400) : 0)
      reply = ask({messages: [{role: 'user', content: ' word'*size}], prompt_cache_key: key, reasoning_effort: 'low',
                                         user: label, max_tokens: @random.rand < 0.03 ? tokens/2 : 8192})
      next sleep(@random.rand(4.0..12.0)) unless reply.code == '200'
      size += tokens + @random.rand(300..5000)
      break if size > 150_000
    end
  rescue StandardError
    # The server stops.
    sleep 1
  end

  def ask(body)
    http = Net::HTTP.new('127.0.0.1', @rig.port)
    http.read_timeout = 600
    http.post('/v1/chat/completions', JSON.generate(body), 'Content-Type' => 'application/json')
  end
end
