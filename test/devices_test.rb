require 'minitest/autorun'
require 'fileutils'
require 'tmpdir'
require_relative '../lib/citron/devices'

class DevicesTest < Minitest::Test
  include Citron
  GIB = 1024**3

  def gpu(index, name = 'AMD Radeon RX 7900 XTX (RADV NAVI31)', type: :discrete, usable: true, used: 0, pci: nil, **rest)
    {index: index, name: name, vendor_id: 0x1002, device_id: 0x744c, type: type, usable: usable, preferred: false,
     heap: 24*GIB, budget: 24*GIB-used, usage: 0, pci: pci}.merge(rest)
  end

  # A card at address behind bridges, as the kernel shows it: links gives
  # the current and the widest link of each device from the root down.
  def with_sysfs(cards)
    Dir.mktmpdir do |dir|
      root = File.join(dir, 'bus')
      FileUtils.mkdir_p(root)
      cards.each do |address, links|
        path = File.join(dir, 'devices/pci0000:00')
        links.each_with_index do |(current, most), i|
          path = File.join(path, i == links.size-1 ? address : format('0000:%02x:%02x.0', i, address[5, 2].hex))
          FileUtils.mkdir_p(path)
          File.write(File.join(path, 'current_link_width'), "#{current}\n") if current
          File.write(File.join(path, 'max_link_width'), "#{most}\n") if most
        end
        File.symlink(path, File.join(root, address))
      end
      yield root
    end
  end

  def test_vulkan_lists_its_devices_without_opening_one
    list = Compute.devices
    assert_kind_of Array, list
    list.each_with_index do |device, i|
      assert_equal i, device[:index]
      assert_equal %i[index name vendor_id device_id type usable preferred heap budget usage pci], device.keys
      assert_operator device[:heap], :>, 0
    end
    assert_operator list.count { |device| device[:preferred] }, :<=, 1
    # Twice, as a server asks again.
    assert_equal list.map { |d| d[:name] }, Compute.devices.map { |d| d[:name] }
  end

  def test_no_driver_is_no_device
    script = 'require ARGV[0]; p Citron::Compute.devices'
    environment = {'VK_DRIVER_FILES' => '/nonexistent', 'VK_ICD_FILENAMES' => '/nonexistent'}
    out = IO.popen([environment, RbConfig.ruby, '-e', script, File.expand_path('../lib/citron/compute', __dir__), err: File::NULL], &:read)
    assert_equal "[]\n", out
  end

  def test_the_link_is_the_narrowest_up_to_the_root
    cards = {'0000:03:00.0' => [[16, 16], [16, 16], [16, 16], [16, 16]],
             # A slot of four lanes; the card's own bridge still reports 16.
             '0000:0c:00.0' => [[4, 4], [4, 16], [16, 16], [16, 16]],
             '0000:0d:00.0' => [[255, 255], [nil, nil], [0, 0]]}
    with_sysfs(cards) do |root|
      assert_equal %w[x16 x4\ of\ x16 ?], cards.keys.map { |address| Devices.link(address, root: root).to_s }
      assert_equal '?', Devices.link('0000:99:00.0', root: root).to_s
      cpu = gpu(0, 'Radeon 780M (RADV GFX1103_R1)', type: :integrated)
      other = gpu(1, 'NVIDIA', usable: false, pci: '0000:03:00.0')
      list = [cpu, other, gpu(2, pci: '0000:0c:00.0'), gpu(3, pci: '0000:03:00.0'), gpu(4)]
      assert_equal [3, 2, 4], Devices.usable(list, root: root).map { |d| d[:index] }
      assert_equal [0], Devices.usable([cpu, other], root: root).map { |d| d[:index] }
    end
  end

  def test_the_table
    with_sysfs('0000:0c:00.0' => [[4, 4], [16, 16]]) do |root|
      list = [gpu(0, 'llvmpipe', usable: false, budget: nil, usage: nil), gpu(1, used: 3*GIB/2, pci: '0000:0c:00.0', preferred: true)]
      header, cpu, card = Devices.table(list, root: root).lines.map { |line| line.split(/ {2,}/).map(&:strip) }
      assert_equal ['GPU', 'Name', 'Usable', 'VRAM GiB', 'free', 'used', 'PCI address', 'PCIe link'], header
      assert_equal ['0', 'llvmpipe', 'no', '24.00', '24.00', '?', '?', '?'], cpu
      assert_equal ['1', 'AMD Radeon RX 7900 XTX (RADV NAVI31)', 'yes, default', '24.00', '22.50', '1.50', '0000:0c:00.0', 'x4 of x16'], card
      assert_match(/needs an RDNA3/, Devices.table(list.first(1), root: root))
    end
    assert_equal "No GPU found: Vulkan lists none.\n", Devices.table([])
  end
end
