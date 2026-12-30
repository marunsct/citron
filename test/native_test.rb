require 'minitest/autorun'
require 'tempfile'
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

  # The message names options that exist.
  def test_a_full_gpu_names_the_options_that_shrink_it
    error = assert_raises(RuntimeError) { Citron::Compute.check(Citron::Compute::OUT_OF_DEVICE_MEMORY) }
    help = File.read(File.expand_path('../bin/citron', __dir__))
    named = error.message.scan(/--[a-z-]+/)
    assert_includes named, '--loop-on-request'
    named.each { |flag| assert_includes help, "'#{flag} " }
  end
end
