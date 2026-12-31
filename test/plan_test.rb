require 'minitest/autorun'
require_relative 'support/recorded_gpu'
require_relative '../lib/citron/prompt_cache'
require_relative '../lib/citron/plan'

class PlanTest < Minitest::Test
  include Citron
  GIB = 1024.0**3
  TAPS = [13,14,20,24,32].freeze
  # What a plan needs of a DraftGraph.
  Draft = Struct.new(:taps, :arena_bytes)

  # The target that prefills 4096 tokens at once.
  MODEL = RecordedGpu.model.tap do |model|
    model.metadata.merge!('general.file_type'=>23, 'general.architecture'=>'qwen4exp')
    model.metadata.freeze
    %w[gate down].each { |name| model.tensors.fetch("blk.0.ffn_#{name}_exps.weight") }
  end

  def plan(slots, context, model: MODEL, draft: Draft.new(TAPS, 0), **options)
    without_tables { Plan.for(model, slots: slots, context: context, draft: draft, **options) }
  end

  # The quantization tables come with the shaders, which rake test does not
  # build. RecordedGpu gives them this size.
  def without_tables(&block)
    binread = File.method(:binread)
    File.stub(:binread, ->(path, *rest) { path.to_s.end_with?('iq-tables.bin') ? "\0"*65_536 : binread.call(path, *rest) }, &block)
  end

  # Record the server's graphs and add up what each asks of the device.
  def allocated(slots, context, **options)
    layout = Plan.layout_options(MODEL, context/slots, slots: slots, taps: TAPS, **options)
    RecordedGpu.stub(:model, MODEL) do
      RecordedGpu.open(context/slots, **layout) do |_, _, graphs|
        return graphs.sum(&:resident_arena_bytes) + graphs.filter_map(&:workspace_bytes).max
      end
    end
  end

  def test_the_plan_is_what_the_graphs_of_a_server_take
    looped = {looped: RecordedGpu::Adapter.new, loop_context: 65_536}
    [[4, 680_000], [6, 678_000], [8, 680_000], [16, 680_000], [1, 262_144], [4, 680_000, looped]].each do |slots, context, options|
      made = plan(slots, context, **options.to_h)
      assert_equal allocated(slots, context, **options.to_h), made.total, "#{slots} slots of #{context}"
      assert(Plan::PARTS.all? { |part| made[part] >= 0 }, made.to_h.inspect)
      assert_equal options ? true : false, made.loop.positive?
      next if options || slots == 1
      # Weights and work, each slot's states, each token's keys and values.
      assert_in_delta 13.23 + 0.121*slots + context*11_521/GIB, made.total/GIB, 0.02
    end
  end

  def test_the_plan_lays_out_what_the_prompt_cache_opens
    adapter = RecordedGpu::Adapter.new
    [{slots: 4}, {slots: 1}, {slots: 4, batched: false}, {slots: 2, langfix: true}, {slots: 4, draft: true}, {slots: 4, draft: true, loop_context: 65_536},
     {slots: 4, looped: true}].each do |options|
      draft, looped = options[:draft], options[:looped] || options[:loop_context]
      opened = nil
      open = ->(model, capacity, **given) { opened = [model, capacity, given] }
      Weights.stub(:loop_adapter, adapter) do
        DraftGraph.stub(:new, Draft.new(TAPS, 0)) do
          Qwen4Verifier.stub(:open, open) do
            cache = PromptCache.new(MODEL, nil, 100_000, **options.except(:draft, :looped), draft: ('d' if draft), looped: ('a' if looped))
            # With a grid, as here, the graphs do not depend on the prompt.
            cache.instance_variable_set(:@grid, 2048)
            cache.send(:bind, 5)
          end
        end
      end
      model, capacity, given = opened
      planned = Plan.layout_options(model, capacity, taps: (TAPS if draft), looped: (adapter if looped), **options.except(:draft, :looped))
      assert_equal given.except(:gpu_index, :lifetime), planned, options.inspect
    end
  end

  def test_a_drafter_counts_with_a_ring_for_each_slot
    tensors = Hash.new do |all, name|
      dims, type = case name
                   when 'fc.weight' then [[10_240,2048],'Q8_0']
                   when 'selector_hidden.weight' then [[2048,256],'Q8_0']
                   when /selector_/ then [[256,248_320],'BF16']
                   when /output_norm|(attn|ffn)_norm/ then [[2048],'F32']
                   when /_conv_base/ then [[2048,2,2],'F32']
                   when /_conv_proj/ then [[2048,512],'Q8_0']
                   when /attn_[qk]_norm/ then [[128],'F32']
                   when /attn_(q|output)\./ then [[2048,2048],'Q8_0']
                   when /attn_[kv]\./ then [[2048,256],'Q8_0']
                   when /ffn_(up|gate)/ then [[2048,6144],'Q8_0']
                   when /ffn_down/ then [[6144,2048],'Q8_0']
                   when 'token_embd.weight' then [[2048,248_320],'Q8_0']
                   end
      all[name] = GGUF::Tensor.new(name, dims, type, 0) if dims
    end
    def tensors.fetch(name) = self[name] || super
    names = %w[fc.weight selector_hidden.weight selector_predecessor.weight selector_successor.weight enc.output_norm.weight output_norm.weight token_embd.weight]
    5.times do |i|
      names.concat(%w[attn_norm.weight attn_conv_base attn_conv_proj.weight ffn_norm.weight ffn_conv_base ffn_conv_proj.weight attn_q_norm.weight attn_k_norm.weight
                      attn_q.weight attn_output.weight attn_k.weight attn_v.weight ffn_up.weight ffn_gate.weight ffn_down.weight].map { |n| "blk.#{i}.#{n}" })
    end
    names.each { |name| tensors[name] }
    metadata = {'dflash.target_layers'=>TAPS, 'tokenizer.ggml.mask_token_id'=>5, 'tokenizer.ggml.tokens'=>{array_length: 248_320}, 'general.architecture'=>'dflash',
                'dflash.attention.layer_norm_rms_epsilon'=>1e-6}
    {'block_count'=>5,'block_size'=>8,'embedding_length'=>2048,'feed_forward_length'=>6144,'attention.head_count'=>16,'attention.head_count_kv'=>2,
     'attention.sliding_window'=>2048,'attention.sliding_window_pattern'=>[1]*5,'attention.causal'=>1,'conv_kernel_size'=>2,'conv_group_size'=>16,
     'selector_rank'=>256,'selector_top_k'=>16,'rope.freq_base'=>1e7,'target_feature'=>'hc_mixed','attention.key_length'=>128,'attention.value_length'=>128,
     'rope.dimension_count'=>128}.each { |key, value| metadata["dflash.#{key}"] = value }
    # The drafter uses the target's output projection.
    target = MODEL.dup
    target.tensors = MODEL.tensors.merge('output.weight'=>GGUF::Tensor.new('output.weight', [2048,248_320], 'Q8_0', 0))
    GGUF.stub(:new, RecordedGpu::Model.new(metadata, tensors, File::NULL)) do
      four, eight = [4, 8].map { |slots| plan(slots, 680_000, model: target, draft: 'drafter.gguf') }
      assert_in_delta 0.30, four.drafter/GIB, 0.03
      assert_equal 4*10*DraftGraph::RING_WORDS*4, eight.drafter-four.drafter
      assert_equal plan(4, 680_000, model: target).total+four.drafter, four.total
    end
  end
end
