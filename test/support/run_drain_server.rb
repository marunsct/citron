# The server that check-gpu-drain starts in its test: the real one with its
# prompt caches, over GPUs that only remember what they were given. A long
# prompt takes as long to read as several short replies to write.
require_relative 'fake_gpu'
require_relative 'server_rig'

options = ARGV.each_slice(2).to_h
count, context = options.fetch('--slots').split('x').map(&:to_i)
gpus = options.fetch('--gpu').split(',').map(&:to_i)
sessions = options.fetch('--cache-sessions', '4')

class SlowTarget < FakeGpu::Target
  def prefill(ids)
    sleep ids.size*30e-6
    super
  end

  # One token, without end.
  def step(id)
    sleep 0.0005
    self.script = [1000]
    super
  end
end

open = ->(*, slots:, **, &ready) { ready.call(SlowTarget.new(slots)) }
Citron::Qwen4Verifier.define_singleton_method(:open, open)
# Host memory never binds here: only the number of conversations does.
store = Citron::SessionStore.new(ram_mib: 40_960, meminfo: '/nonexistent')
kept = sessions == 'auto' ? 10_000 : Integer(sessions)*gpus.size
engine = ->(_index, _gpu, capacity, slots) { Citron::PromptCache.new(nil, nil, capacity, slots: slots, sessions: kept, store: store) }
rig = ServerRig.new(engine: engine, port: Integer(options.fetch('--listen')), gpu_index: gpus, parallel: count, context_size: count*context)
rig.app.instance_variable_get(:@store).close
rig.app.instance_variable_set(:@store, store)
rig.engines.each { |cache| cache.instance_variable_set(:@vocab, rig.app.instance_variable_get(:@vocab)) }
trap('TERM') { exit!(0) }
sleep
