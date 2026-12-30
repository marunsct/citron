require 'minitest/autorun'
require 'fileutils'
require 'open3'
require 'tmpdir'
require_relative '../lib/citron/build'

class BuildTest < Minitest::Test
  # In a hook or a rebase git's own variables name another repository, which
  # these commands must never touch.
  def setup = @git_env = ENV.keys.grep(/\AGIT_/).to_h { |name| [name, ENV.delete(name)] }
  def teardown = ENV.update(@git_env)

  def git(dir, *args)
    out, status = Open3.capture2e('git', '-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', *args)
    assert status.success?, out
    out.strip
  end

  def test_the_record_of_a_build
    Dir.mktmpdir do |dir|
      assert_equal({ruby: RUBY_VERSION}, Citron::Build.facts(dir))
      FileUtils.mkdir(File.join(dir, 'build'))
      Citron::Build.record(dir, commit: 'abc')
      Citron::Build.record(dir, glslc: 'shaderc 1')
      facts = Citron::Build.facts(dir)
      assert_equal({commit: 'abc', built: 'abc', glslc: 'shaderc 1', ruby: RUBY_VERSION}, facts)
      assert_equal "commit abc, glslc shaderc 1, Ruby #{RUBY_VERSION}", Citron::Build.describe(facts)

      # Ruby code runs from the checkout: its commit counts, not the build's.
      git(dir, 'init', '-q')
      git(dir, 'commit', '-q', '--allow-empty', '-m', 'one')
      head = git(dir, 'rev-parse', '--short=12', 'HEAD')
      facts = Citron::Build.facts(dir)
      assert_equal [head, 'abc'], facts.values_at(:commit, :built)
      assert_match(/\Acommit #{head} \(extension built at abc\)/, Citron::Build.describe(facts))
    end
  end
end
