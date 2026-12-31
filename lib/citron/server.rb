require_relative '../citron'
require_relative 'timings'
require_relative 'server/boot'
require_relative 'server/service'
require_relative 'server/refusals'
require_relative 'server/http'
require_relative 'server/props'
require_relative 'server/stats'
require_relative 'server/control'
require_relative 'server/priority'
require_relative 'server/completion'
require_relative 'server/run'
require_relative 'server/cache_api'
require_relative 'server/admin'
require_relative 'server/messages'
require_relative 'server/responses'
require_relative 'server/tokenize'
require_relative 'server/auth'

module Citron
  # The HTTP server. Each part of it is a module in lib/citron/server/.
  class Server
    Timings = Citron::Timings

    include Boot
    include Service
    include Refusals
    include Http
    include Props
    include Stats
    include Controls
    include Completion
    include Run
    include CacheApi
    include Admin
    include Messages
    include Responses
    include Tokenize
    include Auth
  end
end
