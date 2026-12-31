require 'minitest/autorun'
require_relative '../lib/citron/slot_scheduler'
require_relative 'support/engine_contract'
require_relative 'support/recorded_gpu'
require_relative 'support/sim_target'
# For its stand-in targets; slots_test runs its own tests.
require_relative 'slots_test'
Minitest::Runnable.runnables.delete(SlotsTest)

# Every target PromptCache runs on in a test keeps the promises the real one
# keeps, so that what a test shows about the cache holds on a card.
class RecordedVerifierContractTest < Minitest::Test
  include EngineContract
  include EngineContract::Sequence
  include EngineContract::Slots
  include EngineContract::Copies
  include EngineContract::Verification
  include EngineContract::Segments

  # Rows of the size asked for, which a recording does not return by itself.
  ROWS = lambda do |_ctx, _offset, _scratch, _scratch_bytes, bytes, rows, _file, upload|
    raise 'fewer rows than asked for' if upload && rows.bytesize < bytes
    upload ? nil : (rows || ''.b) << ("\0"*bytes)
  end

  def with_target(slots)
    RecordedGpu.open(32_768, slots: slots, batched: slots > 1, batch: 4096, penalties: true, prompt_tokens: 0,
                             taps: [9, 17, 25, 33, 39], device_features: true) do |target, *|
      # RecordedGpu puts the real method back.
      Citron::Compute.define_singleton_method(:transfer_kv, &ROWS)
      yield target
    end
  end
end

class SimTargetContractTest < Minitest::Test
  include EngineContract
  include EngineContract::Sequence
  include EngineContract::Slots
  include EngineContract::Copies
  include EngineContract::Verification
  include EngineContract::Segments

  # Without a VirtualClock its costs would be slept for.
  def with_target(slots)
    target = SimTarget.new(slots, 32_768)
    target.define_singleton_method(:sleep) { |_| }
    yield target
  end
end

class BatchTargetContractTest < Minitest::Test
  include EngineContract
  include EngineContract::Sequence
  include EngineContract::Slots
  def with_target(slots) = yield(SlotsTest::BatchTarget.new(slots))
end

class SegmentTargetContractTest < Minitest::Test
  include EngineContract
  include EngineContract::Sequence
  include EngineContract::Slots
  include EngineContract::Segments
  def with_target(slots) = yield(SlotsTest::SegmentTarget.new(slots))
end
