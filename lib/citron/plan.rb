require_relative 'qwen4_verifier'
require_relative 'draft_graph'
require_relative 'devices'
require_relative 'sampling'

module Citron
  # The GPU memory that a replica of the server takes, in bytes by part. It
  # comes from the same layout code that Qwen4Verifier.open records, in about
  # a second, without a GPU or reading any weights.
  #
  # weights: the target's layers. kv, state: the conversations of all slots.
  # scratch: what the GPU works in, and tables. head: the output projection.
  # drafter: all of DFlash2. loop: what passes two and three keep besides.
  Plan = Struct.new(:slots, :context, :weights, :kv, :state, :scratch, :head, :drafter, :loop, keyword_init: true)

  class Plan
    PARTS = %i[weights kv state scratch head drafter loop].freeze
    GIB = 1024.0**3

    # What the server's options come down to for a layout, as
    # PromptCache#bind passes it on (test/plan_test.rb compares the two).
    def self.layout_options(model, capacity, slots:, taps: nil, looped: nil, loop_context: nil, langfix: false, batched: true)
      batch = Qwen4.prefill_batch(capacity, model: model, capacity: capacity, verifier: !!taps, looped: loop_context ? nil : looped)
      batch = [batch, 2048].min if loop_context
      {langfix: langfix, candidates: Sampling::MAX_TOP_K, penalties: true, taps: taps || [], batch: batch, ordinary: !taps, looped: looped,
       device_features: true, prompt_tokens: 0, slots: slots, batched: batched && slots > 1 && !ENV.key?('CITRON_SPLIT_FFN'),
       **(loop_context ? {loop_context: [loop_context, capacity].min} : {})}
    end

    # context: tokens of all slots together, as --context-size. draft: a
    # drafter's file, or its DraftGraph. looped: the adapter's file, or its
    # tensors; loop_context: as --loop-on-request.
    def self.for(model, slots:, context:, draft: nil, looped: nil, loop_context: nil, langfix: false, batched: true)
      capacity = context / slots
      draft = DraftGraph.new(draft, 8, target: model, slots: slots) if draft.is_a?(String)
      looped = Weights.loop_adapter(looped) if looped.is_a?(String)
      groups = Qwen4Verifier.layout(model, capacity, cached: true,
                                    **layout_options(model, capacity, slots: slots, taps: draft&.taps, looped: looped, loop_context: loop_context,
                                                     langfix: langfix, batched: batched))
      *layers, head = groups
      # Later passes live in the arena of the group whose weights they share,
      # which is what that group holds beyond its own words.
      own = ->(group) { group.instance_variable_get(:@words)*4 }
      first = layers.reject { |group| group.pass.positive? }
      weights = layers.sum(&:resident_weight_bytes)
      kv = first.sum { |group| group.kv_bytes(capacity) } * slots
      state = first.sum { |group| group.zero.sum { |_, words| words*4 } } * slots
      workspace = groups.filter_map(&:workspace_bytes).max || 0
      new(slots: slots, context: context, weights: weights, kv: kv, state: state,
          scratch: first.sum(&own) - weights - kv - state + workspace,
          head: head.resident_arena_bytes, drafter: draft ? draft.arena_bytes : 0,
          loop: first.sum { |group| group.resident_arena_bytes - own[group] })
    end

    def total = PARTS.sum { |part| self[part] }
    def to_h = super.merge(total: total)
  end
end
