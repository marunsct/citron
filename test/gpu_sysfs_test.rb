require 'fileutils'
require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/gpu_sysfs'

class GpuSysfsTest < Minitest::Test
  GpuSysfs = Citron::GpuSysfs
  CARD = '0000:03:00.0'

  def setup
    @root = Dir.mktmpdir
    # The root port, the slot's link; two bridges of the card; the card.
    @dir = File.join(@root, 'pci0000:00', '0000:00:01.1', '0000:01:00.0', '0000:02:00.0', CARD)
    FileUtils.mkdir_p(File.join(@dir, 'hwmon', 'hwmon4'))
    File.symlink(@dir, File.join(@root, CARD))
    put('', vendor: '0x1002', mem_info_vram_used: 23_731_372_032, mem_info_vram_total: 25_753_026_560, gpu_busy_percent: 97, current_link_width: 16, max_link_width: 16,
            current_link_speed: '16.0 GT/s PCIe')
    put('hwmon/hwmon4', temp1_input: 63_000, temp1_label: 'edge', temp1_crit: 100_000, temp2_input: 78_400, temp2_label: 'junction', temp2_crit: 110_000, temp3_input: 70_000,
                        temp3_label: 'mem', temp3_crit: 0, power1_average: 281_000_000, power1_cap: 339_000_000, fan1_input: 1200, freq1_input: 2_482_000_000, freq2_input: 1_249_000_000)
    [['../..', 4], ['..', 16]].each { |up, width| put(up, current_link_width: width, current_link_speed: '16.0 GT/s PCIe', max_link_width: 16) }
  end

  def teardown = FileUtils.remove_entry(@root)

  def put(dir, **files) = files.each { |name, value| File.write(File.join(@dir, dir, name.to_s), "#{value}\n") }
  def read = GpuSysfs.new(root: @root).read(File.join(@root, CARD))

  def test_everything_that_the_kernel_tells
    assert_equal({vram_used: 23_731_372_032, vram_total: 25_753_026_560, busy_pct: 97, temp_c: {'edge' => 63, 'junction' => 78, 'mem' => 70},
                  temp_crit_c: {'edge' => 100, 'junction' => 110}, power_w: 281, power_cap_w: 339, fan_rpm: 1200, core_mhz: 2482, mem_mhz: 1249,
                  link_width: 4, link_gts: 16.0, link_width_max: 16}, read)
  end

  def test_what_is_missing_or_unreadable_is_left_out
    %w[gpu_busy_percent mem_info_vram_used hwmon/hwmon4/power1_average hwmon/hwmon4/temp1_input hwmon/hwmon4/temp2_label].each { |file| File.delete(File.join(@dir, file)) }
    # A read that fails, as one does while the card is reset.
    File.delete(File.join(@dir, 'mem_info_vram_total'))
    FileUtils.mkdir(File.join(@dir, 'mem_info_vram_total'))
    put('hwmon/hwmon4', power1_input: 60_500_000, fan1_input: '', freq1_input: 'n/a')
    values = read
    assert_equal %i[link_gts link_width link_width_max mem_mhz power_cap_w power_w temp_c temp_crit_c], values.keys.sort
    assert_equal [{'temp2' => 78, 'mem' => 70}, 61], values.values_at(:temp_c, :power_w)
    FileUtils.rm_r(File.join(@dir, 'hwmon'))
    refute_includes read.keys, :temp_c
    assert_equal({}, GpuSysfs.new(root: @root).read(File.join(@root, '0000:99:00.0')))
    assert_equal({}, GpuSysfs.new(root: @root).read(nil))
  end

  def test_unknown_links
    put('../..', current_link_width: 255)
    assert_equal 16, read[:link_width]
    # Without speeds, the fewest lanes count.
    put('../..', current_link_width: 8, current_link_speed: 'Unknown')
    assert_equal 8, read[:link_width]
    # A slower link of more lanes may carry less.
    put('../..', current_link_width: 16, current_link_speed: '2.5 GT/s PCIe')
    put('..', current_link_width: 8)
    assert_equal [16, 2.5], read.values_at(:link_width, :link_gts)
  end

  def test_cards_are_found_by_address_or_by_order
    second = File.join(@root, '0000:0a:00.0')
    FileUtils.mkdir_p(second)
    File.write(File.join(second, 'vendor'), "0x1002\n")
    File.write(File.join(second, 'mem_info_vram_total'), "1\n")
    devices = [{index: 1, pci: '0000:0a:00.0'}, {index: 2, pci: CARD, preferred: true}]
    sysfs = GpuSysfs.new(root: @root, devices: -> { devices })
    assert_equal({1 => second, nil => File.join(@root, CARD)}, sysfs.locate([1, nil]))
    assert_equal 'pci', sysfs.matched
    # The processor's own GPU may have no address, and is not asked about.
    devices.unshift({index: 0})
    assert_equal({1 => second, 2 => File.join(@root, CARD)}, sysfs.locate([1, 2]))
    assert_equal 'pci', sysfs.matched
    devices.shift
    devices.each { |d| d.delete(:pci) }
    assert_equal({1 => File.join(@root, CARD), 2 => second, 7 => nil}, sysfs.locate([1, 2, 7]))
    assert_equal 'order', sysfs.matched
    # A third Vulkan device has no directory here: the order says nothing.
    devices << {index: 3}
    assert_equal({1 => nil}, sysfs.locate([1]))
    [Citron::GpuError, RuntimeError, Errno::ENOENT].each do |error|
      assert_equal({nil => nil}, GpuSysfs.new(root: @root, devices: -> { raise error, 'no Vulkan' }).locate([nil]))
    end
  end
end
