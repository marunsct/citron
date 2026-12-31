module Citron
  # rake gpu_checks: what docs/gpu-checks.md lists. A check is a "## title"
  # with a "Minutes:" line, a "Pass:" line and a sh block of commands.
  class GpuChecks
    Check = Struct.new(:title, :minutes, :pass, :commands)

    attr_reader :checks

    def initialize(text, only: nil)
      @checks = text.split(/^## /).drop(1).filter_map do |section|
        commands = section[/^```sh\n(.*?)^```/m, 1] or next
        Check.new(section.lines.first.strip, section[/^Minutes: (.*)/, 1].to_i, section[/^Pass: (.*)/, 1], commands)
      end
      @checks.select! { |check| check.title.downcase.include?(only.downcase) } if only
    end

    # The variables a check's commands use, that the environment lacks.
    def missing(check, env = ENV) = check.commands.scan(/\$([A-Z_]+)/).flatten.uniq.reject { |name| env.key?(name) }

    # Print every check; with run, run them one after another too. True
    # unless one failed or could not run.
    def report(run: false, out: $stdout)
      results = @checks.each_with_index.map do |check, i|
        out.puts "# #{i+1}. #{check.title} (about #{check.minutes} min)", "# passes when: #{check.pass}", check.commands, ''
        next unless run
        unless (names = missing(check)).empty?
          out.puts "NOT RUN: set #{names.join(', ')}", ''
          next [check, false]
        end
        out.flush
        [check, system('sh', '-ec', check.commands)]
      end.compact
      out.puts "#{@checks.size} checks, about #{@checks.sum(&:minutes)} minutes of a GPU"
      results.each { |check, ok| out.puts "#{ok ? 'exit 0' : 'FAILED'}  #{check.title}" }
      results.all?(&:last)
    end
  end
end
