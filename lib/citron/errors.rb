module Citron
  # What a client got wrong: answered with status (400 by default), a code
  # its software can act on and the message as written. An ArgumentError, so
  # that the command line reports a bad setting as before. Anything else
  # that fails, a plain ArgumentError from the engine included, is the
  # server's fault: logged, and answered as "Inference failed".
  class RequestError < ArgumentError
    # code: a stable name for the mistake; param: the request field that
    # holds it; details: more fields for the error object.
    attr_reader :code, :param, :status, :details

    def initialize(message = nil, code: 'invalid_request', param: nil, status: 400, **details)
      super(message)
      @code, @param, @status, @details = code, param, status, details
    end
  end

  # The engine or a GPU failed; the request itself was fine.
  class EngineError < StandardError; end
end
