require 'minitest/autorun'
require 'stringio'
require 'tempfile'
require_relative '../lib/citron/host_memory'

class HostMemoryTest < Minitest::Test
  GIB, MIB = 1024**3, 1024**2

  def with_host(available, total = 16*GIB)
    Tempfile.create('meminfo') do |info|
      write = ->(avail) { File.write(info.path, "MemTotal: #{total/1024} kB\nMemAvailable: #{avail/1024} kB\n") }
      write.(available)
      yield Citron::HostMemory.new(3*MIB, meminfo: info.path), write
    end
  end

  # What the cache holds plus what the host can spare above its floor
  # (a tenth of its memory, at least 4 GiB), up to the cache's size.
  def test_budget_follows_the_memory_the_host_can_spare
    with_host(30*GIB) do |memory, host|
      assert_equal 3*MIB, memory.budget(0)
      host.(4*GIB - MIB)
      memory.instance_variable_set(:@read_at, nil)
      assert_equal 2*MIB, memory.budget(3*MIB) # Below the cache's size.
      host.(GIB)
      memory.instance_variable_set(:@read_at, nil)
      assert_equal 0, memory.budget(3*MIB)
    end
    with_host(20*GIB, 96*GIB) do |memory, _|
      memory.budget(0)
      assert_in_delta 9.6*GIB, memory.floor, MIB
    end
  end

  def test_release_waits_for_enough_freed_memory
    memory = Citron::HostMemory.new(GIB)
    memory.released(100*MIB)
    refute memory.release
    memory.released(Citron::HostMemory::RELEASE_BYTES)
    assert memory.release
    assert_equal memory.released_bytes, memory.returned_bytes
    assert memory.release(force: true)
    assert_operator memory.to_h[:process_anon_bytes], :>, 0
  end
end
