module Citron
  # CITRON_PROFILE=1 adds up where the GPU thread spends its time while it
  # has work, and prints the totals to stderr each time it runs out of work.
  # Top-level sections (named without a slash) cover the busy period without
  # overlapping; "other" is what they leave out. Sections with a slash in
  # their name are parts of a top-level one.
  module Profile
    ENABLED = ENV['CITRON_PROFILE'] == '1'

    @sections = Hash.new { |h,k| h[k] = [0, 0.0] }
    @busy_since = nil

    class << self
      def enabled? = ENABLED

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

      # Time the block under name (when enabled) and return its value.
      def time(name)
        return yield unless ENABLED
        started = clock
        @busy_since ||= started
        begin
          yield
        ensure
          entry = @sections[name]
          entry[0] += 1
          entry[1] += clock-started
        end
      end

      def count(name, n = 1)
        @sections[name][0] += n if ENABLED
      end

      # Print and reset the totals of the busy period that just ended.
      def report
        return unless ENABLED && @busy_since
        wall = clock-@busy_since
        top = @sections.reject { |name,_| name.include?('/') }.sum { |_,(_,ms)| ms }
        lines = @sections.sort_by { |name,_| name }.map do |name,(n,ms)|
          format('  %-28s %7d x %10.1f ms  (%5.1f%%)%s', name, n, ms, 100*ms/wall, ms.zero? || n.zero? ? '' : format('  %.3f ms each', ms/n))
        end
        warn format("citron profile: busy %.1f ms\n%s\n  %-28s %20.1f ms  (%5.1f%%)", wall, lines.join("\n"), 'other', wall-top,
                    100*(wall-top)/wall)
        @sections.clear
        @busy_since = nil
      end
    end
  end
end
