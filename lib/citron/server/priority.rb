require_relative '../errors'
require_relative '../scheduler'

module Citron
  class Server
    features << 'priority'

    # How urgent a request is, for its place in line (Scheduler). Whoever says
    # it first in this order counts: citron.priority in the body, the
    # X-Citron-Priority header, and with --client-priority-hints OpenAI's
    # service_tier and what a client is known to mean by headers of its own
    # (Foreign.hint). Clients send those two without a thought of this server,
    # so by default they change nothing.
    module Priority
      # The tiers that ask for more or less than the usual service.
      TIERS = {'priority' => 'high', 'flex' => 'low'}.freeze

      # What the request itself says, or nil. headers: gives request headers
      # by name. hints: whether service_tier counts.
      def self.asked(data, headers, hints: false)
        own = data['citron']['priority'] if data['citron'].is_a?(Hash)
        header = headers['x-citron-priority']
        check(own, 'citron.priority') || check(header, 'X-Citron-Priority') || (TIERS[data['service_tier']] if hints)
      end

      def self.check(value, param)
        return if value.nil?
        named = value.downcase if value.is_a?(String)
        return named if Scheduler::PRIORITIES.include?(named)
        raise RequestError.new("#{param} must be #{Scheduler::PRIORITIES[0..1].join(', ')} or #{Scheduler::PRIORITIES.last}", param: param)
      end
      private_class_method :check
    end
  end
end
