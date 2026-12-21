module Citron
  class GGUF
    Tensor = Struct.new(:name, :dims, :type, :offset)
    TYPES = %w[F32 F16 Q4_0 Q4_1 - - Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 F64 IQ1_M BF16].freeze
    FORMATS = %w[C c S< s< L< l< e C].concat([nil, nil, 'Q<', 'q<', 'E']).freeze
    SIZES = [1, 1, 2, 2, 4, 4, 4, 1, nil, nil, 8, 8, 8].freeze
    attr_reader :tensors, :metadata, :path, :directory_end, :data_offset

    def initialize(path)
      @path = path
      @metadata = {}
      @tensors = {}
      File.open(path, 'rb') do |file|
        @io = file
        raise 'expected GGUF v3' unless read(4) == 'GGUF' && number(4) == 3
        count, keys = read(16).unpack('Q<2')
        keys.times do
          key = string
          @metadata[key] = value(number(4), keep_array: key.start_with?('qwen4exp.', 'dflash.'))
        end
        count.times do
          name = string
          dims = read(8 * number(4)).unpack('Q<*')
          # Some writers pad every shape to four dimensions; trailing ones
          # carry no information (ggml treats them as absent).
          dims.pop while dims.size > 1 && dims.last == 1
          type = number(4)
          @tensors[name] = Tensor.new(name, dims, TYPES.fetch(type, type.to_s), number(10))
        end
        alignment = @metadata.fetch('general.alignment', 32)
        @directory_end = file.pos
        base = @data_offset = (file.pos + alignment - 1) / alignment * alignment
        @tensors.each_value { |t| t.offset += base }
      end
    end

    private

    def read(size)
      data = @io.read(size)
      raise EOFError unless data && data.bytesize == size
      data
    end

    def number(type)
      read(SIZES.fetch(type)).unpack1(FORMATS.fetch(type))
    end

    def string
      read(number(10))
    end

    def value(type, keep_array: false)
      return string if type == 8
      return number(type) unless type == 9

      element = number(4)
      length = number(10)
      return read(length * SIZES.fetch(element)).unpack(FORMATS.fetch(element) + '*') if keep_array && element != 8
      if element == 8
        length.times do
          bytes = number(10)
          @io.seek(bytes, IO::SEEK_CUR)
        end
      else
        @io.seek(length * SIZES.fetch(element), IO::SEEK_CUR)
      end
      { array_length: length }
    end
  end
end
