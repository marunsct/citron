require 'minitest/autorun'
require 'open3'
require_relative 'support/dashboard_demo'
require_relative 'support/dashboard_preview'

# The dashboard's page: its script runs under node (support/page_dom.js stands in
# for a browser) against a whole server with made-up GPUs, and its colours are
# checked by arithmetic. How it looks takes a browser: rake dashboard_demo.
class DashboardPageTest < Minitest::Test
  CHECKS = File.expand_path('support/page_checks.js', __dir__)
  HTML = File.read(Citron::Dashboard::HTML)
  NODE = system('node', '--version', out: File::NULL, err: File::NULL)

  def check(demo, *names)
    skip 'node is not installed' unless NODE
    out, status = Open3.capture2e('node', CHECKS, demo.respond_to?(:url) ? demo.url : demo, *names)
    assert status.success?, "#{out}\n#{demo.rig.log[-2000..] if demo.respond_to?(:rig)}"
    assert_equal names.size, out.scan(/^ok /).size
  end

  def with(**options)
    demo = DashboardDemo.new(traffic: false, **options)
    yield demo
  ensure
    demo&.close
  end

  # Two requests that stand still: one decodes, one is 60% through its prompt.
  def hold(demo)
    [['GPU 1', 0], ['GPU 2', 2]].each_with_index do |(gpu, slot), i|
      timings = Citron::Timings.new
      timings.enqueued(timings.send(:clock)-9000)
      timings.granted(5.0)
      timings.slot = slot
      timings.start_prompt(60_000, 40_000)
      i.zero? ? (timings.finish_prompt; 220.times { timings.record_token }) : timings.advance_prompt(20_000)
      demo.app.send(:track, {id: "chatcmpl-running#{i}", key: "0a1b2c3#{i}", label: 'run-400/code', gpu: gpu, effort: 'low', loop_passes: 1, prompt_tokens: 100_000, timings: timings})
      demo.app.instance_variable_get(:@scheduler).instance_variable_get(:@free)[i] -= 1
    end
  end

  def test_the_page
    with do |demo|
      hold(demo)
      # As servers wrote them before records had a version.
      demo.app.request_log.add(t: Time.now.to_f-300, id: 'chatcmpl-an-older-server', status: 'ok', finish_reason: 'stop', gpu: 'GPU 1', key: 'abcdef01', duration_ms: 5000, queue_ms: 20, prompt_tokens: 9000,
                               cached_tokens: 4000, prefill_tokens: 5000, prefill_ms: 1200, generated_tokens: 300, decode_ms: 3000, decode_per_second: 99.7, cache_path: 'live', cache_reason: 'diverged')
      check(demo, 'every part is there', 'no chart is empty, whatever the window', 'ticks of counted things are whole', 'the first line says how the server is', 'why a request was slow',
            'the answers agree with the first line', 'an incident shows at once', 'numbers that are kept say of when they are', 'a server that goes silent',
            'parts that fail are asked for less and less, and say so', 'the list has no holes', 'tables stay when they are read', 'links lead to what is below the first line',
            'phases differ, and colours mean phases', 'a GPU that is out of service is not called busy',
            'a request opens, and its address leads back to it', 'refused requests and those of older servers show', 'filters ask the server and live in the address', 'what clients send stays text',
            'new rows come in without touching the others', 'how often it asks', 'a server that does not answer', 'keyboard and screen reader', 'a theme is kept', 'settings are read when somebody looks')
    end
  end

  def test_buttons_for_gpus
    with(hours: 1) { |demo| check(demo, 'draining a GPU, and the last one') }
    with(hours: 1, admin_token: 'the-token') { |demo| check(demo, 'the admin token is asked for and kept nowhere') }
    with(hours: 1) { |demo| demo.app.stub(:local?, false) { check(demo, 'no buttons for those who may not press them') } }
  end

  def test_a_server_that_has_just_started
    with(history: false) { |demo| check(demo, 'a server without requests') }
  end

  def test_a_server_with_one_gpu
    ServerRig.open(engine: DemoEngine.method(:new), parallel: 2) do |rig|
      demo = Struct.new(:rig) { def url = "http://127.0.0.1:#{rig.port}" }.new(rig)
      check(demo, 'a server with one GPU')
    end
  end

  # rake dashboard_preview, recorded for a shorter while.
  def test_the_preview
    maker = DashboardPreview.new(warm: 8, frames: 6, step: 1)
    said = DashboardPreview::SCENARIOS.keys.zip(maker.recorded).to_h
    html = maker.page(maker.data(said))
    assert_operator html.bytesize, :<, DashboardPreview::MOST_BYTES
    # The real page: its script as it is, and nothing from anywhere else.
    HTML.scan(%r{<script>.*?</script>}m).each { |script| assert_includes html, script }
    assert_empty html.scan(%r{https?://[^'"\s]*}).uniq - ['http://www.w3.org/2000/svg']
    assert_empty html.scan(/<link|<iframe|<img| src=/)
    assert_empty html.scan(%r{/(?:home|root|tmp|var|usr|mnt|opt)/[^"]*}).uniq
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'preview.html')
      File.binwrite(path, html)
      File.binwrite("#{path}.said", JSON.generate(said.transform_values { |a| a['timeline'] }))
      check(path, 'the preview works without a server', 'the preview is of today, whenever that is', 'the preview changes nothing and leads nowhere', 'the timeline of the preview is that of the server')
    end
  end

  def test_no_other_site_can_frame_it_or_feed_it
    with(history: false) do |demo|
      policy = demo.rig.get('/dashboard')['content-security-policy']
      assert_includes policy, "frame-ancestors 'none'"
      assert_includes policy, "connect-src 'self'"
    end
    refute_match(%r{(?:src|href)="https?://}, HTML)
    refute_match(/@import|url\(["']?http/, HTML)
    assert_operator HTML.bytesize, :<, 120_000
  end

  # --- colours: WCAG contrast of what the style declares, in both themes

  def self.colours(selector)
    block = HTML[/^\s*#{Regexp.escape(selector)} \{\n?(.*?)\n\s*\}/m, 1] or raise "no #{selector}"
    block.scan(/--([\w-]+): (#\h{6});/).to_h
  end

  LIGHT = colours(':root')
  DARK = colours(':root[data-theme="dark"]')

  def luminance(hex)
    r, g, b = hex.scan(/\h\h/).map { |part| (v = part.hex/255.0) <= 0.04045 ? v/12.92 : ((v+0.055)/1.055)**2.4 }
    0.2126*r + 0.7152*g + 0.0722*b
  end

  def contrast(a, b)
    dark, light = [luminance(a), luminance(b)].sort
    (light+0.05)/(dark+0.05)
  end

  def test_contrast
    assert_in_delta 21.0, contrast('#ffffff', '#000000'), 0.01
    text = [%w[ink card], %w[ink page], %w[ink hover], %w[ink pressed], %w[ink-2 card], %w[ink-2 page], %w[ink-2 hover], %w[link card], %w[link hover], %w[good card], %w[warn card], %w[bad card],
            %w[good hover], %w[warn hover], %w[bad hover], %w[good good-bg], %w[warn warn-bg], %w[bad bad-bg]]
    marks = %w[wait setup prefill decode rest control focus bad].flat_map { |name| [[name, 'card'], ([name, 'page'] unless name == 'control')].compact }
    {'light' => LIGHT, 'dark' => DARK}.each do |theme, colours|
      text.each { |ink, on| assert_operator contrast(colours.fetch(ink), colours.fetch(on)), :>=, 4.5, "#{theme}: #{ink} on #{on}" }
      marks.each { |mark, on| assert_operator contrast(colours.fetch(mark), colours.fetch(on)), :>=, 3.0, "#{theme}: #{mark} on #{on}" }
    end
  end

  # The phases touch in the timeline, so they do not differ by hue alone.
  def test_neighbouring_phases_differ_in_lightness
    {'light' => LIGHT, 'dark' => DARK}.each do |theme, colours|
      [%w[setup prefill], %w[prefill decode]].each { |a, b| assert_operator contrast(colours.fetch(a), colours.fetch(b)), :>=, 1.25, "#{theme}: #{a} next to #{b}" }
    end
  end

  # The system's dark theme and the chosen one are the same colours.
  def test_one_dark_theme
    assert_equal DARK, self.class.colours(':root:not([data-theme="light"])')
    assert_equal LIGHT.keys, DARK.keys
  end

  # Every colour, class and ID that the page uses is one that it declares.
  def test_nothing_is_undeclared
    style, script = HTML[%r{<style>(.*?)</style>}m, 1], HTML.scan(%r{<script>(.*?)</script>}m).join
    assert_empty HTML.scan(/var\(--([\w-]+)\)/).flatten.uniq - LIGHT.keys - %w[sans mono c]
    ids = HTML.scan(/ id="([\w-]+)"/).flatten
    assert_empty script.scan(/\$\('([\w-]+)'\)/).flatten.uniq - ids
    assert_empty HTML.scan(/(?:href="#|aria-labelledby=")([\w-]+)/).flatten.uniq - ids
    classes = style.scan(/\.([a-z][\w-]*)/).flatten.uniq
    used = script.scan(/class: '([^'$]*)'/).flat_map { |(names)| names.split } + HTML.scan(/ class="([^"]*)"/).flat_map { |(names)| names.split }
    assert_empty used.uniq - classes
  end
end
