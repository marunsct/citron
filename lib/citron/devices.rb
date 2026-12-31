require_relative 'compute'

module Citron
  # The GPUs of this machine: what Compute.devices knows of them, the width
  # of their PCIe link, and the order in which a server would use them.
  module Devices
    extend self

    PCI = '/sys/bus/pci/devices'
    # The narrowest PCIe link between a card and the processor, and the lanes
    # that the card itself has. Either is nil if unknown.
    Link = Struct.new(:lanes, :card) do
      def to_s
        return '?' unless lanes
        card && card != lanes ? "x#{lanes} of x#{card}" : "x#{lanes}"
      end
    end

    # A card often sits behind bridges of its own, which report x16 whatever
    # the slot has, so walk up to the root and keep the narrowest link.
    def link(address, root: PCI)
      dir = File.realpath(File.join(root, address))
      card = lanes(dir, 'max_link_width')
      narrowest = nil
      while File.basename(dir).match?(/\A\h+:\h\h:\h\h\.\h\z/)
        narrowest = [narrowest, lanes(dir, 'current_link_width')].compact.min
        dir = File.dirname(dir)
      end
      Link.new(narrowest, card)
    rescue SystemCallError
      Link.new
    end

    # What this process may hold on a GPU, by its driver; nil if it does not
    # tell. Some list the extension and leave the value 0.
    def budget(device) = (device[:budget] if device[:budget]&.positive?)

    # The bytes a new process may take on a GPU: its budget, which leaves out
    # what others hold, or the whole heap where the driver tells no budget.
    def available(device) = budget(device) ? [budget(device)-device[:usage], 0].max : device[:heap]

    # Bytes that other processes hold, nil if unknown.
    def used(device) = budget(device) && [device[:heap]-budget(device)+device[:usage], 0].max

    # Bytes in use on a GPU now, whoever holds them, nil if unknown. From the
    # kernel where it tells, as a driver's budget may keep a margin.
    def in_use(device, root: PCI)
      Integer(File.read(File.join(root, device[:pci].to_s, 'mem_info_vram_used')))
    rescue SystemCallError, ArgumentError
      used(device)
    end

    # The GPUs that --gpu all stands for: every RDNA3 card, the widest link
    # first. An integrated GPU counts only if there is no card.
    def usable(devices, root: PCI)
      usable = devices.select { |d| d[:usable] }
      cards = usable.reject { |d| d[:type] == :integrated }
      (cards.empty? ? usable : cards).sort_by { |d| [-(d[:pci] && link(d[:pci], root: root).lanes || 0), d[:index]] }
    end

    # --list-gpus
    def table(devices, root: PCI)
      return "No GPU found: Vulkan lists none.\n" if devices.empty?
      gib = ->(bytes) { bytes ? format('%.2f', bytes/1024.0**3) : '?' }
      rows = devices.map do |d|
        note = d[:usable] ? (d[:preferred] ? 'yes, default' : 'yes') : 'no'
        [d[:index].to_s, d[:name], note, gib[d[:heap]], gib[available(d)], gib[used(d)], d[:pci] || '?', d[:pci] ? link(d[:pci], root: root).to_s : '?']
      end
      rows.unshift(['GPU', 'Name', 'Usable', 'VRAM GiB', 'free', 'used', 'PCI address', 'PCIe link'])
      widths = rows.transpose.map { |column| column.map(&:size).max }
      text = rows.map { |row| row.each_with_index.map { |cell, i| (3..5).cover?(i) ? cell.rjust(widths[i]) : cell.ljust(widths[i]) }.join('  ').rstrip << "\n" }.join
      text << "Citron needs an RDNA3 Radeon.\n" if devices.none? { |d| d[:usable] }
      text
    end

    private

    def lanes(dir, file)
      width = File.read(File.join(dir, file)).to_i
      # 0 and 255 stand for unknown.
      width if width.between?(1, 32)
    rescue SystemCallError
      nil
    end
  end
end
