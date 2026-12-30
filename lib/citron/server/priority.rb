require_relative '../errors'
require_relative '../scheduler'

module Citron
  class Server
    features << 'priority'

    # How urgent a request is, for its place in line (Scheduler). Whoever says
    # it first in this order counts: citron.priority in the body, the
    # X-Citron-Priority header, OpenAI's service_tier, and what a client is
    # known to mean by headers of its own (Foreign.hint).
    module Priority
      # The tiers that ask for more or less than the usual service.
      TIERS = {'priority' => 'high', 'flex' => 'low'}.freeze

      # What the request itself says, or nil. headers: gives request headers
      # by name.
      def self.asked(data, headers)
        own = data['citron']['priority'] if data['citron'].is_a?(Hash)
        header = headers['x-citron-priority']
        check(own, 'citron.priority') || check(header, 'X-Citron-Priority') || TIERS[data['service_tier']]
      end

      def self.check(value, param)
        return value if value.nil? || Scheduler::PRIORITIES.include?(value)
        raise RequestError.new("#{param} must be #{Scheduler::PRIORITIES[0..1].join(', ')} or #{Scheduler::PRIORITIES.last}", param: param)
      end
      private_class_method :check
    end
  end
end
