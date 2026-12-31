module Citron
  # Adds up where each GPU thread spends its time while it has work. The
  # totals are always kept (a few clock reads per step): GET /metrics
  # reports them since the server started, by section and by phase. With
  # CITRON_PROFILE=1 each thread also prints the totals of every busy
  # period to stderr when it runs out of work.
  #
  # Top-level sections (named without a slash) cover the busy period without
  # overlapping; "other" is what they leave out. Sections with a slash in
  # their name are parts of a top-level one.
  #
  # Each thread keeps its own totals, so a server with one GPU thread per
  # replica reports each GPU separately, under its thread's name.
  module Profile
    ENABLED = ENV['CITRON_PROFILE'] == '1'

    # sections: this busy period's; lifetime: since start, busy_ms closed
    # busy periods only (#lifetime adds the open one).
    Totals = Struct.new(:sections, :busy_since, :lifetime, :busy_ms)

    # Card time by phase, from the sections that make it up. decode_batched
    # is the shared steps (plain rows and batch speculation rounds), less
    # any step that ran alone; decode_alone is a request decoding by
    # itself, with the drafter or one token at a time. "other" is the
    # rest of the busy time: mostly host work between steps (sampling,
    # streaming, resuming requests).
    PHASES = {
      'prefill' => ['turn/prefill', 'turn/checkpoint'],
      'cache' => ['turn/select session', 'turn/rewind', 'turn/activate', 'turn/change passes', 'turn/shared restore',
                  'turn/pin restore', 'turn/pin', 'turn/disk claim', 'sync', 'prepare'],
      'decode_batched' => ['step', '-step/alone'],
      'decode_alone' => ['turn/first token', 'step/alone', 'draft/speculate']
    }.freeze

    @threads = []
    @mutex = Mutex.new

    class << self
      def enabled? = ENABLED

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

      # Time the block under name and return its value.
      def time(name)
        totals = current
        started = clock
        away = Thread.current[:citron_away].to_f
        totals.busy_since ||= started
        begin
          yield
        ensure
          ms = clock-started-(Thread.current[:citron_away].to_f-away)
          entry = totals.sections[name]
          entry[0] += 1
          entry[1] += ms
          entry = totals.lifetime[name]
          entry[0] += 1
          entry[1] += ms
        end
      end

      # Keep the block's time, spent on other requests, out of the sections
      # open around it. Thread.current[] is per fiber, and so per request.
      def away
        started = clock
        begin
          yield
        ensure
          Thread.current[:citron_away] = Thread.current[:citron_away].to_f + clock - started
        end
      end

      def count(name, n = 1)
        current.sections[name][0] += n
        current.lifetime[name][0] += n
      end

      # Close this thread's busy period, and with CITRON_PROFILE=1 print
      # its totals.
      def report
        totals = current
        return unless totals.busy_since
        sections = totals.sections
        wall = clock-totals.busy_since
        totals.busy_ms += wall
        totals.busy_since = nil
        if ENABLED
          top = sections.reject { |name,_| name.include?('/') }.sum { |_,(_,ms)| ms }
          lines = sections.sort_by { |name,_| name }.map do |name,(n,ms)|
            format('  %-28s %7d x %10.1f ms  (%5.1f%%)%s', name, n, ms, 100*ms/wall, ms.zero? || n.zero? ? '' : format('  %.3f ms each', ms/n))
          end
          thread = Thread.current.name
          warn format("citron profile%s: busy %.1f ms\n%s\n  %-28s %20.1f ms  (%5.1f%%)", thread ? " (#{thread})" : '', wall,
                      lines.join("\n"), 'other', wall-top, 100*(wall-top)/wall)
        end
        sections.clear
      end

      # Every thread's totals since it started: [[name, busy_ms, {section => [n, ms]}], ...].
      # Read from another thread: copies, never the live hashes.
      def lifetime
        now = clock
        threads = @mutex.synchronize do
          @threads.select! { |thread,_| thread.alive? }
          @threads.dup
        end
        threads.map do |thread, totals|
          since = totals.busy_since
          # Hash#dup does not let the owning thread run, so it never sees
          # its hash under iteration.
          sections = totals.lifetime.dup.to_h { |k,(n,ms)| [k, [n, ms]] }
          [thread.name || 'citron', totals.busy_ms + (since ? now-since : 0.0), sections]
        end
      end

      # Milliseconds by phase (PHASES, and "other" for the rest of the
      # busy time) from one thread's sections.
      def phases(busy_ms, sections)
        out = PHASES.to_h do |phase, names|
          [phase, names.sum { |name| name.start_with?('-') ? -sections.fetch(name[1..], [0, 0.0])[1] : sections.fetch(name, [0, 0.0])[1] }]
        end
        out.transform_values! { |ms| [ms, 0.0].max }
        out['other'] = [busy_ms - out.values.sum, 0.0].max
        out
      end

      # Batched steps and batch speculation rounds by how many requests
      # shared one: {1 => n, 2 => n, ...}.
      def rows(sections)
        sections.each_with_object({}) do |(name, (n, _)), out|
          rows = name == 'step/alone' ? 1 : name[/\A(?:step\/rows|speculate) (\d+)(?:x\d+)?\z/, 1]&.to_i or next
          out[rows] = out.fetch(rows, 0) + n
        end.sort.to_h
      end

      # Prometheus text for GET /metrics.
      def prometheus
        threads = lifetime
        return +'' if threads.empty?
        out = +"# HELP citron_gpu_busy_seconds_total Time a GPU thread had work.\n# TYPE citron_gpu_busy_seconds_total counter\n"
        threads.each { |name, busy, _| out << format(%(citron_gpu_busy_seconds_total{thread="%s"} %.3f\n), name, busy/1000) }
        out << "# HELP citron_gpu_phase_seconds_total GPU thread time by phase: prefill, cache, decode_batched, decode_alone, other.\n"
        out << "# TYPE citron_gpu_phase_seconds_total counter\n"
        threads.each do |name, busy, sections|
          phases(busy, sections).each { |phase, ms| out << format(%(citron_gpu_phase_seconds_total{thread="%s",phase="%s"} %.3f\n), name, phase, ms/1000) }
        end
        out << "# HELP citron_gpu_section_seconds_total GPU thread time by profile section (CITRON_PROFILE names).\n"
        out << "# TYPE citron_gpu_section_seconds_total counter\n"
        threads.each do |name, _, sections|
          sections.sort.each { |section, (_, ms)| out << format(%(citron_gpu_section_seconds_total{thread="%s",section="%s"} %.3f\n), name, section, ms/1000) }
        end
        out << "# HELP citron_gpu_section_calls_total Times each profile section ran.\n# TYPE citron_gpu_section_calls_total counter\n"
        threads.each do |name, _, sections|
          sections.sort.each { |section, (n, _)| out << %(citron_gpu_section_calls_total{thread="#{name}",section="#{section}"} #{n}\n) }
        end
        out
      end

      private def current
        Thread.current.thread_variable_get(:citron_profile) || begin
          totals = Totals.new(Hash.new { |h,k| h[k] = [0, 0.0] }, nil, Hash.new { |h,k| h[k] = [0, 0.0] }, 0.0)
          @mutex.synchronize { @threads << [Thread.current, totals] }
          Thread.current.thread_variable_set(:citron_profile, totals)
        end
      end
    end
  end
end
