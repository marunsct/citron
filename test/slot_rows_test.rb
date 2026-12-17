require 'minitest/autorun'
require_relative '../lib/citron/slot_rows'

class SlotRowsTest < Minitest::Test
  KV, STATE, SNAPSHOTS, WEIGHT = 1000, 5000, 9000, 20_000
  BUFFERS = [[KV, 400, [4,1], false], [STATE, 64, nil, false], [SNAPSHOTS, 8*16, nil, true]].freeze
  GENERIC, FUSED = 7, 8
  GENERIC_KERNEL = ->(kernel) { kernel == GENERIC }

  def record(*words) = words.fill(0, words.size...16).pack('L16')
  def schedule(start, serial = 0) = [start, serial].pack('L2').ljust(64, "\0")

  # Width-2 rows: attention reads KV, a serial op updates STATE and saves
  # each row's snapshot; a fused kernel takes one record for both rows.
  # Width 1 of a narrower schedule reuses the width-2 attention records.
  def schedules
    base = 160
    params = [record(11, KV, 3), record(12, KV, 3),
              record(13, STATE, 0, SNAPSHOTS, WEIGHT), record(14, STATE, 0, SNAPSHOTS+16, WEIGHT)].join
    wide = [base, params, [[GENERIC, schedule(10), 1, 2], [GENERIC, schedule(12, 2), 1, 1],
                           [FUSED, record(STATE, WEIGHT, 2), 4, 2]]]
    narrow = [320, record(15, STATE), [[GENERIC, schedule(10), 1, 1], [GENERIC, schedule(20), 1, 1]]]
    [wide, narrow]
  end

  def rows(params, base, first, n) = params.byteslice((first-base)*4, n*64).unpack('L*').each_slice(16).to_a

  def test_all_rows_in_region_zero_keep_the_recorded_params
    s = schedules
    assert_equal s.map { |_, p, _| p }, Citron::SlotRows.new(BUFFERS).relocate(s, [0, 0], GENERIC_KERNEL)
  end

  def test_each_row_moves_its_slot_operands_by_whole_slots
    s = schedules
    wide, = Citron::SlotRows.new(BUFFERS).relocate(s, [0, 2], GENERIC_KERNEL)
    attention = rows(wide, 160, 160, 2)
    assert_equal [11, KV, 3], attention[0].first(3)
    assert_equal [12, KV+2*400, 3], attention[1].first(3)
    serial = rows(wide, 160, 192, 2)
    assert_equal [13, STATE, 0, SNAPSHOTS, WEIGHT], serial[0].first(5)
    assert_equal [14, STATE+2*64, 0, SNAPSHOTS+16+2*128, WEIGHT], serial[1].first(5)
  end

  def test_shared_records_move_once_and_narrow_rows_use_their_own_rows
    s = schedules
    wide, narrow = Citron::SlotRows.new(BUFFERS).relocate(s, [3, 1], GENERIC_KERNEL)
    assert_equal KV+3*400, rows(wide, 160, 160, 1)[0][1]
    assert_equal STATE+3*64, narrow.unpack('L16')[1]
  end

  def test_fused_kernels_on_slot_buffers_are_reported
    assert_equal [FUSED], Citron::SlotRows.new(BUFFERS).slot_bound(schedules, GENERIC_KERNEL)
  end

  def test_rows_without_regions_are_refused
    assert_raises(ArgumentError) { Citron::SlotRows.new(BUFFERS).relocate(schedules, [1], GENERIC_KERNEL) }
  end
end
