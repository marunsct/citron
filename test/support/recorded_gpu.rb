require 'minitest/mock'
require_relative '../../lib/citron/qwen4_verifier'

# The production graphs of a Qwen4-35B-A3B without its weights or a GPU: the
# commands they record are kept, and running a chain follows which group's
# output reaches which input. No arithmetic is done.
module RecordedGpu
  D = Hash.new { |h, k| h[k] = nil }.merge(
    'attn_q'=>[2048,8192], 'attn_k'=>[2048,512], 'attn_v'=>[2048,512], 'attn_output'=>[4096,2048],
    'indexer.q_proj'=>[2048,512], 'indexer.k_proj'=>[2048,128], 'attn_qkv_gate'=>[2048,128*80+128*48],
    'ssm_beta_alpha'=>[2048,96], 'ssm_out'=>[6144,2048], 'ffn_gate_exps'=>[2048,512,256], 'ffn_up_exps'=>[2048,512,256],
    'ffn_down_exps'=>[512,2048,256], 'ffn_gate_shexp'=>[2048,512], 'ffn_up_shexp'=>[2048,512], 'ffn_down_shexp'=>[512,2048],
    'hc_attn_down_inject'=>[8192,260], 'hc_ffn_down_inject'=>[8192,260], 'hc_attn_up'=>[256,8192], 'hc_ffn_up'=>[256,8192],
    'output_hc_down'=>[8192,256], 'output_hc_up'=>[256,8192], 'ple_key'=>[2048,8192], 'ple_value'=>[2048,8192], 'output'=>[2048,248320])
  F = {'attn_q_norm'=>[256], 'attn_k_norm'=>[256], 'indexer.q_norm'=>[128], 'indexer.k_norm'=>[128], 'hc_attn_norm'=>[8192],
       'hc_ffn_norm'=>[8192], 'output_hc_norm'=>[8192], 'ffn_gate_inp'=>[2048,256], 'ffn_gate_inp_shexp'=>[2048,1],
       'ssm_conv1d'=>[4,10240], 'ssm_dt'=>[48], 'ssm_a'=>[48], 'ssm_norm'=>[128], 'ple_norm_key'=>[8192],
       'ple_norm_query'=>[8192], 'ple_norm_conv'=>[8192], 'ple_conv1d'=>[4,8192]}.freeze
  EXPERTS = {'ffn_gate_exps'=>'IQ2_XXS', 'ffn_up_exps'=>'IQ2_XXS', 'ffn_down_exps'=>'IQ3_S', 'output'=>'Q4_K'}.freeze

  class Tensors < Hash
    def fetch(name) = self[name] ||= RecordedGpu.tensor(name)
  end

  def self.tensor(name)
    base = name.sub(/\Ablk\.\d+\./,'').sub(/\.(weight|bias)\z/,'')
    return Citron::GGUF::Tensor.new(name,D[base],EXPERTS.fetch(base,'Q8_0'),0) if D[base]
    Citron::GGUF::Tensor.new(name,F.fetch(base),'F32',0)
  end

  Model = Struct.new(:metadata, :tensors, :path)
  METADATA = {'embedding_length'=>2048, 'hyper_connection.count'=>4, 'hyper_connection.low_rank'=>256, 'expert_count'=>256,
              'expert_used_count'=>8, 'attention.layer_norm_rms_epsilon'=>1e-6, 'attention.key_length'=>256, 'attention.head_count'=>16,
              'attention.head_count_kv'=>2, 'attention.indexer.top_k'=>2048, 'attention.indexer.key_length'=>128,
              'attention.indexer.head_count'=>4, 'attention.compress_ratios'=>[4]*41,
              'attention.recurrent_layers'=>(0..40).map { |i| i%4==3 ? 0 : 1 }, 'rope.dimension_count'=>64, 'rope.freq_base'=>1e6,
              'rope.dimension_sections'=>[11,11,10], 'ssm.state_size'=>128, 'ssm.group_count'=>16, 'ssm.time_step_rank'=>48,
              'ple.layers'=>[1], 'ple.conv_kernel'=>4, 'ple.ngram_size'=>3, 'expert_feed_forward_length'=>512,
              'context_length'=>1_048_576, 'block_count'=>41, 'nextn_predict_layers'=>1}.freeze

  def self.model = Model.new(METADATA.transform_keys { |k| "qwen4exp.#{k}" }, Tensors.new, File::NULL)

  # The adapter's tensors by name, zeros of the right sizes.
  class Adapter
    def fetch(name)
      width = name.include?('entry_a_t') ? 16_384 : 8192
      "\0" * (name.match?(/_[ab]_t\z/) ? 128*width*2 : 32_768)
    end
  end

  class Context
    attr_reader :schedules, :parent
    attr_accessor :buffer, :mode
    def initialize(parent)
      @parent, @buffer, @mode, @schedules = parent, Object.new, 0, {0=>[]}
    end
    def begin(mode)
      raise "mode #{mode} recorded twice" if @schedules.key?(mode)
      @schedules[@mode = mode] = []
    end
    def log(*op) = @schedules.fetch(@mode) << op
    def at(address) = address >> 32 == 1 ? [:workspace, address & 0xffff_ffff] : [@buffer, address]
  end

  class Arena
    attr_reader :writes
    def initialize = @writes = Hash.new(0)
    def [](_, n) = "\0"*n
    def []=(at, n, _)
      @writes[at] += 1
    end
    def read_into(_, string) = string
    def +(_) = self
  end

  class Embedding
    def initialize(_model) = @history = []
    def checkpoint = @history.dup
    def restore(history) = @history = history.dup
    def advance_history(id) = @history << id
    def history_after(history, ids) = history + ids
    def write_batch_inputs(_active, ids, histories) = histories.zip(ids).map { |h, id| h + [id] }
    def write_inputs(_active, ids, _images = nil) = @history.concat(ids)
    def close = nil
  end

  # What reached the output head in every pass of the target, as the chain
  # of groups it went through, and the other submissions.
  class Device
    attr_reader :passes, :submissions
    def initialize
      @passes, @submissions, @memory = [], [], {}
    end

    attr_accessor :groups

    def run(chain, mode)
      @submissions << [chain.size, mode]
      names = groups.to_h { |g, name| [g.ctx, [g, name]] }
      chain.each_with_index do |ctx, i|
        ops = ctx.schedules.fetch(mode) { raise "#{names.fetch(ctx)[1]} has no mode #{mode}" }
        graph, name = names.fetch(ctx)
        input = i.zero? ? 'tokens' : nil
        done = false
        ops.each do |op, from, to|
          case op
          when :copy
            @memory[to] = @memory[from] unless done && from == to
            input = @memory[to] if to == ctx.at(graph.input*4)
          when :grid
            next if done
            done = true
            @memory[ctx.at(graph.output*4)] = "#{input} #{name}"
          end
        end
      end
      @passes << @memory[chain.last.at(names.fetch(chain.last)[0].output*4)]
    end
  end

  STUBS = {
    device_name: ->(_) { 'recorded' }, workspace_masks: ->(*) {}, add_kernel: ->(*) { 0 }, add_variant: ->(*) { 0 },
    add_wave32_variant: ->(*) { 0 }, add_matrix_kernel: ->(*) { 0 }, upload: ->(_) { 0 }, compact_staging: ->(*) { 0 },
    finish: ->(_) { 0 }, inputs: ->(*) {}, output: ->(*) {}, input: ->(*) {}, local_copies: ->(*) {}, zero_regions: ->(*) {},
    swap_regions: ->(*) {}, transfer_kv: ->(*) { ''.b },
    upload_region: ->(ctx, owner, _) { ctx.buffer = owner.buffer; 0 },
    begin_prompt: ->(ctx) { ctx.begin(1); 0 }, begin_extra: ->(ctx, i) { ctx.begin(i+2); 0 },
    record_grid: ->(ctx, *) { ctx.log(:grid) }, record_grid_unjoined: ->(ctx, *) { ctx.log(:grid) },
    link: ->(dst, src, input, output, _bytes) { dst.log(:copy, src.at(output), dst.at(input)) }
  }.freeze

  # Opens Citron::Qwen4Verifier on a recorded device and yields it with the
  # Device, whose groups are named by number in recording order.
  def self.open(capacity, **options)
    device = Device.new
    compute = Citron::Compute
    stubs = STUBS.merge(
      run_chain: ->(chain, n, mode, _poll = false) { device.run(chain.first(n), mode); 0 },
      run_target: lambda do |chain, n, head, mode, restore, checkpoint|
        device.run(chain.first(n-1), restore) if restore >= 0
        device.run(chain.first(n-1), Citron::Qwen4VerifierGraph::SAVE) if checkpoint == 1
        device.run(chain.first(head == 1 ? n : n-1), mode)
        0
      end,
      open: lambda do |_bytes, _shader, parent: nil, **_, &work|
        work.call(Context.new(parent), Arena.new)
      end)
    kept = stubs.keys.to_h { |name| [name, compute.respond_to?(name) ? compute.method(name) : nil] }
    stubs.each { |name, body| compute.define_singleton_method(name, &body) }
    binread = File.method(:binread)
    read = ->(path, *rest) { path.to_s.match?(/iq-tables\.bin\z|\.spv\z/) ? "\0"*65_536 : binread.call(path, *rest) }
    transfer = ->(_, _) { Arena.new }
    lifetime = Citron::Compute::Lifetime.new
    File.stub(:binread, read) do
      Citron::Weights.stub(:load, nil) do
        Citron.stub_const(:Qwen4Embedding, Embedding) do
          Citron::Compute::TransferArena.stub(:new, transfer) do
            Citron::Qwen4Verifier.open(model, capacity, lifetime: lifetime, **options) do |verifier|
              active = (verifier.instance_variable_get(:@looped) || verifier.instance_variable_get(:@main)).active
              device.groups = active.each_with_index.map { |(graph, _, _), i| [graph, i] }
              yield verifier, device, active.map(&:first)
            end
          end
        end
      end
    end
  ensure
    kept&.each { |name, method| compute.define_singleton_method(name, method) if method }
  end
end

class Module
  # Replace a constant for the block; the class keeps its rope helper.
  def stub_const(name, value)
    old = const_get(name)
    value.define_singleton_method(:write_rope) { |*args, **kw| old.write_rope(*args, **kw) }
    remove_const(name)
    const_set(name, value)
    yield
  ensure
    remove_const(name)
    const_set(name, old)
  end
end
