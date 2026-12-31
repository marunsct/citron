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

  # The device or its driver reported an error: it is lost or full, or a
  # submission failed. Compute.check and the native code raise it. A broken
  # assumption of the engine's own is a RuntimeError instead: the same request
  # breaks it on any GPU, so it says nothing about this one.
  class GpuError < EngineError; end
end
