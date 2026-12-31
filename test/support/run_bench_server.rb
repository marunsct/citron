# The server that bench-rows-long-context starts in its test: the options that
# it gives bin/citron, over engines without a GPU. SMALLER=N makes each slot
# hold N tokens fewer, CONTEXT_SIZE_SAID=1 without saying so; FAIL=N lets the
# Nth request fail after its first tokens.
require_relative 'server_rig'

options = ARGV.each_slice(2).to_h
slots = Integer(options.fetch('--parallel'))
size = Integer(options.fetch('--context-size')) - slots*Integer(ENV.fetch('SMALLER', '0'))
fail_on = ENV['FAIL']&.to_i
setup = lambda do |engine|
  engine.token_delay = 0.002
  engine.reply = [1000] * 100_000
  engine.fail(RuntimeError.new('the card is gone'), on: fail_on, after: 3) if fail_on
end
rig = ServerRig.new(setup: setup, port: Integer(options.fetch('--listen')[/\d+\z/]), parallel: slots, context_size: size)
rig.app.define_singleton_method(:slots) { super().each { |slot| slot[:n_ctx] += Integer(ENV['SMALLER']) } } if ENV['CONTEXT_SIZE_SAID']
trap('INT') { exit!(0) }
sleep
