require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/options'
require_relative '../lib/citron'

class NativeTest < Minitest::Test
  def test_native_conversion_respects_ruby_string_ownership
    packed = [1.5, -2.0].pack('e*')
    original = 'abcd'
    output = original.dup
    Citron::Weights.ggml_fp32_to_fp16_row(packed, output, 2)
    assert_equal [0x3e00, 0xc000], output.unpack('S<*')
    assert_equal 'abcd', original
    assert_raises(FrozenError) { Citron::Weights.ggml_fp32_to_fp16_row(packed, original.freeze, 2) }
    assert_raises(RangeError) { Citron::Weights.ggml_fp32_to_fp16_row(packed, 'abc', 2) }
  end

  def test_mapping_views_track_bounds_and_lifetime
    Tempfile.create('citron-weights') do |f|
      f.write('01234567')
      f.flush
      mapping = Citron::Weights.map_weights(f.fileno, f.size)
      view = (mapping + 2) + 3
      GC.compact
      assert_equal '567', view[0, 3]
      assert_raises(RangeError) { view[2, 2] }
      assert_raises(IOError) { view[0, 1] = 'x' }
      out = +'xyz'
      assert_same out, view.read_into(0, out)
      assert_equal '567', out
      kept = out.dup
      view.read_into(0, out)
      assert_equal '567', kept
      assert_raises(RangeError) { view.read_into(1, +'abc') }
      assert_raises(FrozenError) { view.read_into(0, 'abc'.freeze) }
      Citron::Weights.unmap_weights(mapping)
      assert_raises(IOError) { view[0, 1] }
    end
  end

  # The sizes come from the model file: a damaged one must not end the process.
  def test_an_empty_ngram_table_is_refused
    rows = lambda do |sizes|
      out = "\0" * 24
      Citron::Weights.ple_rows([1,2,3].pack('L*'), 3, [0,0].pack('L*'), 2, [1,2,3].pack('Q*'), [0,7].pack('L*'), sizes.pack('L*'), 1, 99, out)
      out.unpack('L*')
    end
    assert_equal 6, rows.([7,9]).size
    assert_raises(ArgumentError) { rows.([7,0]) }
  end

  # Which GPU fails is told by the class: what the device reports, and not
  # arguments that the engine got wrong.
  def test_only_what_the_device_reports_is_a_gpu_error
    [-1, -2, -4, -13, 2].each { |status| assert_raises(Citron::GpuError) { Citron::Compute.check(status) } }
    assert_instance_of RuntimeError, assert_raises { Citron::Compute.check(Citron::Compute::REFUSED) }
    assert_nil Citron::Compute.check(0)
    assert_equal [Citron::EngineError, StandardError], Citron::GpuError.ancestors[1, 2]
    # The extension on its own defines the same classes.
    native = File.expand_path('../build/citron-native/citron_native', __dir__)
    script = 'require ARGV[0]; require ARGV[1]; print Citron::GpuError.superclass, Citron::EngineError.superclass'
    out = IO.popen([RbConfig.ruby, '-e', script, native, File.expand_path('../lib/citron/errors', __dir__)], &:read)
    assert_equal 'Citron::EngineErrorStandardError', out
  end

  # The message names options that exist.
  def test_a_full_gpu_names_the_options_that_shrink_it
    error = assert_raises(Citron::GpuError) { Citron::Compute.check(Citron::Compute::OUT_OF_DEVICE_MEMORY) }
    named = error.message.scan(/--[a-z-]+/)
    assert_includes named, '--loop-on-request'
    named.each { |flag| assert_includes Citron::Options::BY_NAME, flag.delete_prefix('--') }
  end
end
