require_relative 'errors'
require_relative 'native'

module Citron
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
    SAVE_STATE = 22
    LOAD_STATE = 23

    def self.record_state_transfers(ctx, ranges)
      [[SAVE_STATE,:output],[LOAD_STATE,:input]].each do |mode,method|
        check(begin_extra(ctx, mode-2))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    # into: strings to reuse, one per range, as a previous read_state
    # returned them. Copying into memory that is already faulted in is
    # several times faster than filling fresh allocations.
    def self.read_state(arena, ranges, into = nil)
      ranges.each_with_index.map do |(offset,words),i|
        buffer = into&.[](i)
        if buffer && buffer.bytesize == words*4 && !buffer.frozen?
          arena.read_into(offset*4,buffer)
        else
          arena[offset*4,words*4]
        end
      end
    end

    # (offset, bytes) pairs packed for Compute.zero_regions.
    def self.pack_ranges(ranges) = ranges.flat_map { |offset,words| [offset*4,words*4] }.pack('Q*')

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : zeros(words*4)
      end
    end

    # Resetting a sequence writes the same few range sizes of zeros each time.
    def self.zeros(bytes) = (@zeros ||= {})[bytes] ||= ("\0" * bytes).freeze

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]
      def read_into(offset, string) = pointer(offset,string.bytesize).read_into(0,string)

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    # VK_ERROR_OUT_OF_DEVICE_MEMORY: the arenas exceed the VRAM budget.
    OUT_OF_DEVICE_MEMORY = -2

    # VK_ERROR_INITIALIZATION_FAILED: what src/compute.c returns for arguments
    # it cannot work with. No submission or wait ever does.
    REFUSED = -3

    def self.check(status)
      if status == OUT_OF_DEVICE_MEMORY
        raise GpuError, 'GPU memory is full: lower --context-size, --slots or the tokens of --loop-on-request, or leave out --draft (--print-config shows what each takes)'
      end
      raise status == REFUSED ? RuntimeError : GpuError, "Vulkan returned #{status}" unless status.zero?
    end

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
