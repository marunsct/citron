require 'json'
require_relative '../errors'

module Citron
  class Server
    # What a client may still change about a request that runs: one object per
    # request, set by an HTTP thread and read by Sampling on the GPU thread.
    class Control
      def end_reasoning = @reasoning_ended = true
      def reasoning_ended? = !!@reasoning_ended
    end

    features << 'control'

    # POST /v1/chat/completions/control, as llama-server has it: {"id": the
    # id in the reply's chunks, "action": "reasoning_end"} closes the thinking
    # block of a running (or queued) request as an exhausted reasoning budget
    # does, so that it answers now.
    module Controls
      private

      def control(req, res)
        return error(res, 405, 'Use POST') unless req.request_method == 'POST'
        data = json_body(req, res) or return
        raise RequestError.new('id must be a string', param: 'id') unless data['id'].is_a?(String)
        raise RequestError.new('action must be reasoning_end', param: 'action') unless data['action'] == 'reasoning_end'
        found = live_lock.synchronize { @controls&.[](data['id']) }
        return error(res, 404, 'No such request is running', 'not_found') unless found
        found.end_reasoning
        res.body = JSON.generate(ok: true)
      end

      # Requests can be reached by their id from their place in line to their
      # end. One that does not reason has nothing to close.
      def expose_control(job) = live_lock.synchronize { (@controls ||= {})[job.id] = job.options[:control] || Control.new }
      def hide_control(job) = live_lock.synchronize { @controls&.delete(job.id) }
    end
  end
end
