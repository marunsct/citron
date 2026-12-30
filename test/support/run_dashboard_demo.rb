# rake dashboard_demo
require_relative 'dashboard_demo'

$stdout.sync = true
demo = DashboardDemo.new(scenario: ENV.fetch('SCENARIO', 'healthy'), port: Integer(ENV.fetch('PORT', '18080')))
puts "Dashboard: #{demo.url}/dashboard", '', 'Other scenarios, while it runs:'
DashboardDemo::SCENARIOS.each { |name, scenario| puts format('  %s/demo/%-9s %s', demo.url, name, scenario.help) }
puts 'Only from the start, as SCENARIO=NAME:'
DashboardDemo::AT_START.each { |name, scenario| puts format('  %-9s %s', name, scenario.help) }
puts '', 'Ctrl-C stops it.'
begin
  sleep 0.5 until demo.rig.stopped?(0)
  puts 'The server has stopped, as asked.'
rescue Interrupt
  puts
ensure
  demo.close
end
