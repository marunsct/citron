module Citron
  # Named sets of options for --preset, written as in a config file. Each
  # shape fits a 24 GB card with a drafter (citron --print-config shows by
  # how much). A config file adds its own under presets:.
  module Presets
    Preset = Struct.new(:options, :help)

    BUILT_IN = {
      'agents-8' => Preset.new({'slots' => '4x170000'}, '4 slots per GPU: 8 requests on two GPUs, long conversations'),
      'agents-12' => Preset.new({'slots' => '6x113000'}, '6 slots per GPU: 12 requests on two GPUs'),
      'agents-16' => Preset.new({'slots' => '8x85000'}, '8 slots per GPU: 16 requests on two GPUs, shorter conversations'),
      'agents-16-wide' => Preset.new({'slots' => '8x100000'}, 'as agents-16 with more context; leaves about 1 GiB free'),
      'mixed' => Preset.new({'slots' => '4x170000,8x85000'}, 'the first GPU for long conversations, the others for more: 12 requests on two GPUs'),
      'long' => Preset.new({'slots' => '1x262144'}, 'one conversation at a time, as long as the model takes')
    }.freeze

    # Added to a preset as NAME+loop.
    MODIFIERS = {
      'loop' => Preset.new({'loop-on-request' => '65536'}, 'looping on request; needs --looped FILE')
    }.freeze
  end
end
