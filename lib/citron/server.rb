require_relative '../citron'
require_relative 'timings'
require_relative 'server/boot'
require_relative 'server/http'
require_relative 'server/props'
require_relative 'server/stats'
require_relative 'server/completion'
require_relative 'server/run'

module Citron
  # The HTTP server. Each part of it is a module in lib/citron/server/.
  class Server
    Timings = Citron::Timings

    include Boot
    include Http
    include Props
    include Stats
    include Completion
    include Run
  end
end
