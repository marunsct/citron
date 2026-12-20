module Citron
  # CITRON_PROFILE=1 adds up where the GPU thread spends its time while it
  # has work, and prints the totals to stderr each time it runs out of work.
  # Top-level sections (named without a slash) cover the busy period without
  # overlapping; "other" is what they leave out. Sections with a slash in
  # their name are parts of a top-level one.
  #
  # Each thread keeps its own totals, so a server with one GPU thread per
  # replica reports each GPU separately, under its thread's name.
  module Profile
    ENABLED = ENV['CITRON_PROFILE'] == '1'

    Totals = Struct.new(:sections, :busy_since)

    class << self
      def enabled? = ENABLED

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

      # Time the block under name (when enabled) and return its value.
      def time(name)
        return yield unless ENABLED
        totals = current
        started = clock
        away = Thread.current[:citron_away].to_f
        totals.busy_since ||= started
        begin
          yield
        ensure
          entry = totals.sections[name]
          entry[0] += 1
          entry[1] += clock-started-(Thread.current[:citron_away].to_f-away)
        end
      end

      # Keep the block's time, spent on other requests, out of the sections
      # open around it. Thread.current[] is per fiber, and so per request.
      def away
        return yield unless ENABLED
        started = clock
        begin
          yield
        ensure
          Thread.current[:citron_away] = Thread.current[:citron_away].to_f + clock - started
        end
      end

      def count(name, n = 1)
        current.sections[name][0] += n if ENABLED
      end

      # Print and reset this thread's totals for the busy period that just ended.
      def report
        return unless ENABLED
        totals = current
        return unless totals.busy_since
        sections = totals.sections
        wall = clock-totals.busy_since
        top = sections.reject { |name,_| name.include?('/') }.sum { |_,(_,ms)| ms }
        lines = sections.sort_by { |name,_| name }.map do |name,(n,ms)|
          format('  %-28s %7d x %10.1f ms  (%5.1f%%)%s', name, n, ms, 100*ms/wall, ms.zero? || n.zero? ? '' : format('  %.3f ms each', ms/n))
        end
        thread = Thread.current.name
        warn format("citron profile%s: busy %.1f ms\n%s\n  %-28s %20.1f ms  (%5.1f%%)", thread ? " (#{thread})" : '', wall,
                    lines.join("\n"), 'other', wall-top, 100*(wall-top)/wall)
        sections.clear
        totals.busy_since = nil
      end

      private def current
        Thread.current.thread_variable_get(:citron_profile) ||
          Thread.current.thread_variable_set(:citron_profile, Totals.new(Hash.new { |h,k| h[k] = [0, 0.0] }, nil))
      end
    end
  end
end
