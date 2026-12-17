# Mark every floating-point arithmetic result of a SPIR-V module
# NoContraction (exact), in place.
#
# Decode and verification rows run different kernels that are written to
# round identically, step for step: the same products, FMAs and reduction
# trees. That holds only if the driver compiles the arithmetic as written.
# glslang marks a value exact only where it feeds a `precise` one, so the
# same expression can be exact in one kernel and free in another; Mesa 26.2
# then reshapes the free one (contraction, reassociation, folded constants),
# and the rows drift by an ULP that hard expert routing amplifies.
# diagnostics/bench-qwen4-verifier failed at width 2 that way on RADV.
module CitronExactSpirv
  MAGIC = 0x07230203
  # OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv, OpFRem, OpFMod,
  # OpVectorTimesScalar, OpMatrixTimes*, OpVectorTimesMatrix, OpDot
  FLOAT_OPS = [127, 129, 131, 133, 136, 138, 141, 142, 143, 144, 145, 146, 148].freeze
  EXT_INST, TYPE_FLOAT, TYPE_VECTOR, DECORATE, NO_CONTRACTION = 12, 22, 23, 71, 42

  # Returns the module with the decorations added and the number added.
  def self.mark(words)
    raise ArgumentError, 'not SPIR-V' unless words[0] == MAGIC
    floats, results, exact = {}, {}, {}
    first_decorate = nil
    i = 5
    while i < words.size
      count, op = words[i] >> 16, words[i] & 0xffff
      raise ArgumentError, "bad instruction at word #{i}" if count.zero?
      case op
      when TYPE_FLOAT then floats[words[i+1]] = true
      when TYPE_VECTOR then floats[words[i+1]] = true if floats[words[i+2]]
      when DECORATE
        first_decorate ||= i
        exact[words[i+1]] = true if words[i+2] == NO_CONTRACTION
      when *FLOAT_OPS then results[words[i+2]] = true
      # Extended instructions (fma, exp2, inversesqrt...) with a float result.
      when EXT_INST then results[words[i+2]] = true if floats[words[i+1]]
      end
      i += count
    end
    ids = results.keys - exact.keys
    return [words, 0] if ids.empty?
    raise ArgumentError, 'no annotation section' unless first_decorate
    words = words.dup
    words.insert(first_decorate, *ids.flat_map { |id| [(3 << 16) | DECORATE, id, NO_CONTRACTION] })
    [words, ids.size]
  end
end

if $0 == __FILE__
  ARGV.each do |path|
    words, = CitronExactSpirv.mark(File.binread(path).unpack('V*'))
    File.binwrite(path, words.pack('V*'))
  end
end
