require_relative 'dashboard_demo'

# rake dashboard_preview: the dashboard as one file that needs no server, to
# show it to people who cannot run one. The page is the real one, with a script
# before it that answers what it asks for (dashboard_preview.js) from what the
# demo server said in each of a few scenarios.
class DashboardPreview
  SCENARIOS = {'healthy' => ['Healthy', 'Five agents at work on two cards.'], 'full' => ['Full', 'More agents than slots: requests wait, and some are refused.'],
               'failed' => ['One card failed', 'The second card lost its memory to another program.']}.freeze
  WINDOWS = [15, 60, 360, 1440].freeze
  TIMES = %w[now at start last t arrived].freeze
  # Requests from before the last hour: those that did not end well and one in
  # so many of the others.
  EVERY = 14
  MOST_BYTES = 3_000_000

  # warm: seconds that the clients work before anything is recorded. frames:
  # how often /stats/now is recorded then, step seconds apart.
  def initialize(warm: 120, frames: 30, step: 2)
    @warm, @frames, @step = warm, frames, step
  end

  def html = page(data(SCENARIOS.keys.zip(recorded).to_h))

  # What each server said, in the order of SCENARIOS. They run side by side,
  # in processes of their own, since a DemoEngine shares its conversations.
  def recorded
    readers = SCENARIOS.keys.map do |name|
      reader, writer = IO.pipe
      fork do
        reader.close
        writer.write(JSON.generate(record(name)))
        writer.close
        exit!(0)
      end
      writer.close
      reader
    end
    texts = readers.map { |reader| Thread.new { reader.read } }.map(&:value)
    Process.waitall
    texts.map { |text| JSON.parse(text) }
  end

  def data(answers)
    fields = answers.values.flat_map { |a| (a['records']+a['running']).flat_map(&:keys) }.uniq - %w[type stream]
    pack = ->(records) { records.map { |r| r.values_at(*fields).then { |row| row.pop while row.any? && row.last.nil?; row } } }
    # The day before is the same for all.
    before = answers.values.first['records'].select { |r| r['t'] <= -(@warm+5) }
    shared = before.to_h { |r| [r['id'], true] }
    scenarios = answers.to_h do |name, a|
      [name, {help: SCENARIOS[name].last, records: pack.(a['records'].reject { |r| shared[r['id']] || r['t'] <= -(@warm+5) }), running: pack.(a['running']), **a.slice('frames', 'windows', 'lanes')}]
    end
    {step: @step, fields: fields, records: pack.(thinned(before)), scenarios: scenarios, props: answers.values.first['props']}
  end

  def page(data)
    json = JSON.generate(data).gsub('<', '\u003c')
    buttons = SCENARIOS.map { |name, (label, _)| %(<button type="button" data-scenario="#{name}" aria-pressed="#{name == 'healthy'}">#{label}</button>) }.join
    bar = <<~BAR.chomp
      <style>
      .preview { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; padding: 8px 20px; background: var(--warn-bg); color: var(--ink); font-size: 13px; border-bottom: 1px solid var(--line); }
      @media (max-width: 760px) { .preview { padding: 8px 12px; } }
      </style>
      <div class="preview" role="region" aria-label="About this preview"><b>Preview with made-up data</b><div class="group" role="group" aria-label="Scenario" id="preview-scenarios">#{buttons}</div><span id="preview-note" role="status"></span></div>
      <script type="application/json" id="preview-data">#{json}</script>
      <script>
      #{File.read(File.join(__dir__, 'dashboard_preview.js'), encoding: 'UTF-8')}</script>
    BAR
    Citron::Dashboard.html.sub(/^<link rel="icon".*\n/, '').sub(/^<body>\n/) { "<body>\n#{bar}\n" }
  end

  private

  def record(name)
    demo = DashboardDemo.new(scenario: name)
    sleep @warm
    @start = Time.now.to_f
    get = ->(path) { demo.rig.get(path).json }
    windows = WINDOWS.to_h { |minutes| [minutes, dated(get.("/stats/window?minutes=#{minutes}").except('contexts'))] }
    running, timeline = demo.app.send(:running_records), get.('/stats/timeline?seconds=600')
    lanes = demo.app.send(:replicas).map { |r| [r.label, r.slots] }
    frames = Array.new(@frames) do |i|
      sleep [@start+i*@step-Time.now.to_f, 0].max
      get.('/stats/now').except('now')
    end
    props = {citron: get.('/props')['citron'].slice('config', 'config_given', 'plan')}
    records = demo.app.request_log.records(type: 'request').map { |r| r.except('type') }
    {frames: frames, windows: windows, running: dated(running), lanes: lanes, props: props, records: dated(records), timeline: timeline}
  ensure
    demo&.close
  end

  # value with its times as seconds after the start of the recording.
  def dated(value)
    case value
    when Hash then value.to_h { |k, v| [k, TIMES.include?(k) && v.is_a?(Numeric) ? (v-@start).round(2) : dated(v)] }
    when Array then value.map { |v| dated(v) }
    else value
    end
  end

  def thinned(records)
    records.reject.with_index { |r, i| r['t'] < -3700 && r['status'] == 'ok' && r['finish_reason'] != 'length' && i % EVERY != 0 }
  end
end

if $PROGRAM_NAME == __FILE__
  puts 'Recording three demo servers side by side takes three minutes.'
  html = DashboardPreview.new.html
  path = File.expand_path('../../build/dashboard-preview.html', __dir__)
  abort "The preview has #{html.bytesize} bytes, more than #{DashboardPreview::MOST_BYTES}" if html.bytesize > DashboardPreview::MOST_BYTES
  FileUtils.mkdir_p(File.dirname(path))
  File.binwrite(path, html)
  puts "#{path}: #{(html.bytesize/1e6).round(1)} MB, opens in any browser without a server."
end
