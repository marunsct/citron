require 'minitest/autorun'
require 'fileutils'
require 'open3'
require 'tmpdir'
require_relative '../ext/citron/doctor'

# rake doctor
class DoctorTest < Minitest::Test
  ROOT = File.expand_path('..', __dir__)

  # In a hook or a rebase git's own variables name another repository, which
  # these commands must never touch.
  def setup = @git_env = ENV.keys.grep(/\AGIT_/).to_h { |name| [name, ENV.delete(name)] }
  def teardown = ENV.update(@git_env)

  def git(dir, *args)
    out, status = Open3.capture2e('git', '-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', *args)
    assert status.success?, out
    out.strip
  end

  # A PATH with only a glslc that knows some extensions.
  def with_glslc(script)
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'glslc')
      File.write(path, "#!/bin/sh\n#{script}\n")
      File.chmod(0755, path)
      yield Citron::Doctor.new(ROOT, env: {'PATH' => "#{dir}:#{ENV['PATH']}"})
    end
  end

  def test_doctor_asks_glslc_for_what_the_shaders_need
    old = '[ "$1" = --version ] && echo "shaderc v2023.8" && exit 0; echo "probe.comp:2: error: extension not supported: GL_EXT_integer_dot_product" >&2; exit 1'
    with_glslc(old) do |doctor|
      check = doctor.glslc
      assert_equal false, check.ok
      assert_match(/\Ashaderc v2023.8 does not know GL_EXT_integer_dot_product/, check.message)
    end
    with_glslc('[ "$1" = --version ] && echo "shaderc v2025.3"; exit 0') do |doctor|
      assert_equal [true, 'shaderc v2025.3'], doctor.glslc.to_a.drop(1)
    end
    missing = Citron::Doctor.new(ROOT, env: {'PATH' => '/nowhere'})
    assert_equal false, missing.glslc.ok
    assert_match(/not found/, missing.glslc.message)
    assert missing.ruby.ok
  end

  def test_doctor_compares_submodules_with_their_pins
    Dir.mktmpdir do |dir|
      doctor = Citron::Doctor.new(dir)
      assert_equal [false, 'missing: run git submodule update --init'], doctor.submodule('sub').to_a.drop(1)
      sub = File.join(dir, 'sub')
      FileUtils.mkdir(sub)
      assert_equal false, doctor.submodule('sub').ok
      File.write(File.join(sub, 'file'), 'x')
      assert_nil doctor.submodule('sub').ok
      [dir, sub].each { |d| git(d, 'init', '-q') }
      git(sub, 'commit', '-q', '--allow-empty', '-m', 'one')
      one = git(sub, 'rev-parse', 'HEAD')
      git(dir, 'update-index', '--add', '--cacheinfo', "160000,#{one},sub")
      git(dir, 'commit', '-q', '-m', 'pin')
      assert_equal true, doctor.submodule('sub').ok
      git(sub, 'commit', '-q', '--allow-empty', '-m', 'two')
      check = doctor.submodule('sub')
      assert_equal false, check.ok
      assert_includes check.message, one[0, 12]
    end
  end
end
