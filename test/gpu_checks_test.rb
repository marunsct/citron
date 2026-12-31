require 'minitest/autorun'
require 'stringio'
require_relative '../ext/citron/gpu_checks'

# rake gpu_checks
class GpuChecksTest < Minitest::Test
  ROOT = File.expand_path('..', __dir__)

  LIST = "# Checks\n\n## One\n\nMinutes: 3\nPass: it exits 0.\n\n```sh\ntest \"$CITRON_X\" = 1\n```\n\n## Two\n\nMinutes: 4\nPass: never.\n\n```sh\nfalse\ntrue\n```\n\n## Notes\n\nNo commands.\n".freeze

  def test_gpu_checks_are_read_printed_and_run
    out = StringIO.new
    all = Citron::GpuChecks.new(LIST)
    assert_equal %w[One Two], all.checks.map(&:title)
    assert all.report(out: out)
    assert_match(/One \(about 3 min\)\n# passes when: it exits 0\.\ntest .*2 checks, about 7 minutes/m, out.string)
    one = Citron::GpuChecks.new(LIST, only: 'one')
    refute one.report(run: true, out: out)
    assert_includes out.string, 'NOT RUN: set CITRON_X'
    begin
      ENV['CITRON_X'] = '1'
      assert one.report(run: true, out: out)
      # A command that fails fails the check, though later ones pass.
      refute all.report(run: true, out: out)
    ensure
      ENV.delete('CITRON_X')
    end
  end

  def test_the_list_is_complete_and_its_scripts_exist
    checks = Citron::GpuChecks.new(File.read(File.join(ROOT, 'docs/gpu-checks.md'))).checks
    refute_empty checks
    checks.each do |check|
      assert_operator check.minutes, :>, 0, check.title
      refute_nil check.pass, check.title
      check.commands.scan(%r{^(?:diagnostics|bin)/\S+}).each { |file| assert File.executable?(File.join(ROOT, file)), file }
    end
  end
end
