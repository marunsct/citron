# The server that check-gpu-drain starts in its test, over engines without a
# GPU: a long prompt takes about as long to read as a short reply to write.
require_relative 'server_rig'

options = ARGV.each_slice(2).to_h
count, context = options.fetch('--slots').split('x').map(&:to_i)
gpus = options.fetch('--gpu').split(',').map(&:to_i)
setup = lambda do |engine|
  engine.prefill_delay, engine.token_delay = 0.03, 0.002
  engine.reply = [1000] * 1000
  # Of a conversation that was here or on another GPU, all but its last question.
  engine.cached = ->(request) { $seen.include?(request.key) ? request.ids.size*9/10 : 0.tap { $seen << request.key if request.key } }
end
$seen = []
rig = ServerRig.new(setup: setup, port: Integer(options.fetch('--listen')), gpu_index: gpus, parallel: count, context_size: count*context)
trap('TERM') { exit!(0) }
sleep
