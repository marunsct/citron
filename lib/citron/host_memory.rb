module Citron
  # How much host memory the prompt cache may use. The budget is at most
  # the cache's size (--cache-size), and never more than the host can
  # spare: what the cache holds plus the memory the host has available
  # (MemAvailable) above a floor. Everything else the process and the host
  # use counts against it, so the cache gives way when they grow: a smaller
  # cache beats a server the kernel kills for want of memory.
  class HostMemory
    MEMINFO = '/proc/meminfo'
    STATUS = '/proc/self/status'
    # Leave at least this much host memory available, and FLOOR_SHARE of it.
    FLOOR_BYTES = 4*1024**3
    FLOOR_SHARE = 0.1
    # Once evictions have freed this many bytes, #release collects them and
    # returns the pages to the system.
    RELEASE_BYTES = 512*1024**2

    attr_reader :limit, :floor

    def initialize(limit, meminfo: MEMINFO, status: STATUS)
      @limit, @meminfo, @status = limit, meminfo, status
      @released = @returned = 0
      @lock = Mutex.new
    end

    # Bytes the cache may hold now, given that it holds held (read at most
    # once a second along with MemAvailable).
    def budget(held)
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      unless @read_at && now - @read_at < 1
        @read_at = now
        info = meminfo
        @floor = info[:total] && [FLOOR_BYTES, (info[:total]*FLOOR_SHARE).to_i].max
        @ceiling = info[:available] && held + info[:available] - (@floor || FLOOR_BYTES)
      end
      @ceiling ? @ceiling.clamp(0, @limit) : @limit
    end

    # The strings of bytes that the cache let go of are garbage now.
    def released(bytes) = @lock.synchronize { @released += bytes.to_i }

    # Collect garbage and return free heap pages to the system once enough
    # was freed (or when forced). True if it did.
    def release(force: false)
      freed = @lock.synchronize do
        n = @released - @returned
        next 0 unless force || n >= RELEASE_BYTES
        @returned = @released
        n
      end
      return false unless force || freed.positive?
      GC.start
      Citron::Memory.trim if defined?(Citron::Memory)
      true
    end

    def released_bytes = @lock.synchronize { @released }
    def returned_bytes = @lock.synchronize { @returned }

    # Say why the cache shrank, at most once a minute.
    def report(before, after, budget)
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      return if @reported_at && now - @reported_at < 60
      @reported_at = now
      warn format('citron: host memory is low; prompt cache trimmed from %.1f to %.1f GiB (budget now %.1f GiB, limit %.1f GiB)',
                  before/1024.0**3, after/1024.0**3, budget/1024.0**3, @limit/1024.0**3)
    end

    # The process's anonymous memory (RssAnon) and the host's, for metrics.
    def to_h
      anon = File.foreach(@status).find { |line| line.start_with?('RssAnon:') }&.split&.at(1)&.to_i&.*(1024)
      {process_anon_bytes: anon, host_available_bytes: meminfo[:available], host_floor_bytes: @floor}.compact
    rescue SystemCallError
      {}
    end

    private

    # MemTotal and MemAvailable in bytes (nil where missing).
    def meminfo
      fields = {}
      File.foreach(@meminfo) do |line|
        name, value = line.split
        fields[:total] = value.to_i*1024 if name == 'MemTotal:'
        fields[:available] = value.to_i*1024 if name == 'MemAvailable:'
      end
      fields
    rescue SystemCallError
      {}
    end
  end
end
