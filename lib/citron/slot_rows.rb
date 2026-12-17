module Citron
  # Rows of the 2-8 row verification schedules that belong to different
  # resident sequences, the first step towards batched decode across slots.
  #
  # Every per-sequence buffer is slot-major (Graph#slot_reserve): slot s of a
  # buffer starts at base + s*words, and the recorded schedules address slot 0.
  # Generic row ops (the decode, attention-tile and prepare prompt shaders)
  # carry one 16-word params record per row, so moving row r to region
  # regions[r] only adds regions[r]*words to the operands of that row's records
  # that name a slot buffer. Fused row kernels take one record for all rows;
  # those that name a slot buffer need slot-aware shaders (#slot_bound).
  #
  # Operands match a slot buffer by its exact slot-0 base. Transient buffers
  # (verification snapshots, which rows address at base + row*stride) match
  # anywhere inside slot 0.
  class SlotRows
    RECORD_WORDS = 16

    # slot_buffers: [[base, words_per_slot, kv, transient], ...]
    def initialize(slot_buffers)
      @exact = {}
      @inside = []
      slot_buffers.each do |base, words, _kv, transient|
        @exact[base] = words
        @inside << [base, base + words, words] if transient
      end
    end

    # Words to add to OPERAND to reach the same buffer in REGION, or 0.
    def shift(operand, region)
      return 0 if region.zero? || operand.zero?
      words = @exact[operand]
      words ||= @inside.find { |first, last, _| operand >= first && operand < last }&.last
      words ? region * words : 0
    end

    # Each schedule is [base word, packed params, dispatches]; a dispatch is
    # [kernel, schedule or params record, groups, count]. Narrower widths may
    # point into a wider width's records, so all schedules relocate together
    # and every record moves once. Returns the params strings in order.
    def relocate(schedules, regions, generic)
      regions = regions.to_a
      raise ArgumentError, 'rows need regions' if regions.empty?
      raise ArgumentError, 'invalid region' unless regions.all? { |r| r.is_a?(Integer) && r >= 0 }
      words = schedules.map { |_, params, _| params.unpack('L*') }
      return schedules.map { |_, params, _| params.dup } if regions.all?(&:zero?)
      moved = {}
      schedules.each do |_, _, dispatches|
        each_record(dispatches, generic) do |address, row|
          next if moved.key?(address)
          moved[address] = true
          region = regions.fetch(row) { raise ArgumentError, "no region for row #{row}" }
          next if region.zero?
          index = schedules.index { |base, params, _| address >= base && address + RECORD_WORDS <= base + params.bytesize / 4 }
          raise "params record #{address} outside every schedule" unless index
          at = address - schedules[index][0]
          RECORD_WORDS.times do |i|
            word = words[index][at + i] += shift(words[index][at + i], region)
            raise RangeError, "region #{region} beyond 32-bit addresses" if word > 0xffff_ffff
          end
        end
      end
      words.map { |w| w.pack('L*') }
    end

    # Fused row kernels whose single params record names a slot buffer.
    def slot_bound(schedules, generic)
      schedules.flat_map do |_, _, dispatches|
        dispatches.filter_map do |kernel, record, _, _|
          next if generic.call(kernel)
          kernel if record.unpack('L16').any? { |word| word.nonzero? && shift(word, 1).nonzero? }
        end
      end.uniq
    end

    private

    # Yields the word address and row of every generic per-row record. In the
    # 2-8 row schedules each generic dispatch starts at row 0: a serial op's
    # rows run in one workgroup, any other op's rows are its count.
    def each_record(dispatches, generic)
      dispatches.each do |kernel, schedule, _, count|
        next unless generic.call(kernel)
        start, serial = schedule.unpack('L2')
        rows = serial.positive? ? serial : count
        rows.times { |row| yield (start + row) * RECORD_WORDS, row }
      end
    end
  end
end
