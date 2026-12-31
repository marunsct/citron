require_relative 'compute'
require_relative 'devices'

module Citron
  # What the kernel tells about a card: memory, temperature, power, fan,
  # clocks and PCIe link, read from the files of its amdgpu driver. Every one
  # of them may be missing or unreadable, such as while a card is reset, and is
  # then left out.
  class GpuSysfs
    AMD = '0x1002'

    # What one #read found, and how the cards were matched: 'pci' by the
    # address that Vulkan gives, or 'order' where it gives none.
    attr_reader :matched

    # root: as /sys/bus/pci/devices. devices: gives Compute.devices.
    def initialize(root: Devices::PCI, devices: -> { Compute.devices })
      @root, @devices = root, devices
    end

    # The directory of each GPU, by Vulkan index: {1 => path, ...}. index nil
    # stands for the GPU that a server without --gpu uses.
    def locate(indexes)
      list = @devices.call
      places = indexes.to_h { |index| [index, list.index { |device| index ? device[:index] == index : device[:preferred] }] }
      # Another device without an address, such as the processor's own GPU,
      # says nothing about these.
      by_order = cards unless places.each_value.all? { |at| at.nil? || list[at][:pci] }
      @matched = by_order ? 'order' : 'pci'
      # Order says nothing if the two lists are not of the same cards.
      by_order = nil if by_order && by_order.size != list.size
      places.to_h do |index, at|
        address = at && (by_order ? by_order[at] : list[at][:pci])
        [index, address && File.join(@root, address)]
      end
    rescue GpuError, RuntimeError, SystemCallError
      # No Vulkan here, or no such directory.
      indexes.to_h { |index| [index, nil] }
    end

    # A card's values now, those that can be read; {} without a directory.
    #   vram_used, vram_total      bytes, whoever holds them
    #   busy_pct                   the driver's activity. It is near 100
    #                              long before a server is full
    #   temp_c, temp_crit_c        by sensor: edge, junction, mem
    #   power_w, power_cap_w, fan_rpm, core_mhz, mem_mhz
    #   link_width, link_gts       lanes and GT/s of the narrowest link
    #                              between the card and the processor, now
    #   link_width_max             the lanes that the card has
    def read(dir)
      return {} unless dir && File.directory?(dir)
      values = {vram_used: number(dir, 'mem_info_vram_used'), vram_total: number(dir, 'mem_info_vram_total'), busy_pct: number(dir, 'gpu_busy_percent')}
      hwmon = Dir.glob(File.join(dir, 'hwmon', 'hwmon*')).min
      values.merge!(sensors(hwmon)) if hwmon
      values.merge!(link(dir)).compact
    end

    private

    # The PCI addresses of the AMD cards that have memory of their own, in order.
    def cards
      Dir.children(@root).sort.select { |address| text(File.join(@root, address), 'vendor') == AMD && number(File.join(@root, address), 'mem_info_vram_total') }
    end

    def sensors(dir)
      temps, crits = {}, {}
      (1..3).each do |n|
        degrees = number(dir, "temp#{n}_input") or next
        name = text(dir, "temp#{n}_label") || "temp#{n}"
        temps[name] = (degrees/1000.0).round
        crit = number(dir, "temp#{n}_crit")
        # Some drivers say 0 for no limit.
        crits[name] = (crit/1000.0).round if crit&.positive?
      end
      power = number(dir, 'power1_average') || number(dir, 'power1_input')
      cap = number(dir, 'power1_cap')
      core, memory = [1, 2].map { |n| number(dir, "freq#{n}_input")&.fdiv(1e6)&.round }
      {temp_c: (temps unless temps.empty?), temp_crit_c: (crits unless crits.empty?), power_w: power&.fdiv(1e6)&.round,
       power_cap_w: cap&.fdiv(1e6)&.round, fan_rpm: number(dir, 'fan1_input'), core_mhz: core, mem_mhz: memory}
    end

    # As Devices.link: the card's own bridges say x16 whatever the slot has,
    # so walk up and keep the link that carries the least.
    def link(dir)
      at = File.realpath(dir)
      own = number(at, 'max_link_width')
      links = []
      while File.basename(at).match?(/\A\h+:\h\h:\h\h\.\h\z/)
        width, speed = number(at, 'current_link_width'), text(at, 'current_link_speed')&.to_f
        # 0 and 255 stand for unknown.
        links << [width, speed] if width&.between?(1, 32)
        at = File.dirname(at)
      end
      known = links.all? { |_, gts| gts&.positive? }
      width, speed = links.min_by { |lanes, gts| known ? lanes*gts : lanes }
      {link_width: width, link_gts: (speed if speed&.positive?), link_width_max: (own if own&.between?(1, 32))}
    rescue SystemCallError
      {}
    end

    def number(dir, file)
      value = text(dir, file)
      value.to_i if value&.match?(/\A-?\d+/)
    end

    def text(dir, file)
      value = File.read(File.join(dir, file)).strip
      value unless value.empty?
    rescue SystemCallError, IOError
      nil
    end
  end
end
