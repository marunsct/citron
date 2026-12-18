require 'monitor'
require 'tmpdir'
require_relative 'cache_stats'

module Citron
  # File-backed checkpoints spill to a file in TMPDIR that is unlinked as soon as
  # it is opened: they cost disk space instead of memory, and the space is
  # freed whenever the process exits. The page cache keeps recent ones warm.
  # Several GPU threads may share one; positional reads and writes need no
  # lock, the slot table does.
  class SpillFile
    def self.open
      path = File.join(Dir.tmpdir,"citron-#{Process.pid}-#{Random.rand(1<<32).to_s(16)}")
      io = File.open(path,File::RDWR|File::CREAT|File::EXCL,0600)
      File.unlink(path)
      io
    rescue SystemCallError
      io&.close
      raise
    end

    def initialize(slot_bytes)
      @io = self.class.open
      @slot, @free, @refs = slot_bytes, [], []
      @lock = Mutex.new
    end

    def slot_bytes = @slot

    # Save each state range directly, without joining a whole checkpoint in RAM.
    def store(parts)
      raise ArgumentError, 'checkpoint larger than its slot' if parts.sum(&:bytesize) > @slot
      index = @lock.synchronize do
        index = @free.pop || @refs.size
        @refs[index] = 1
        index
      end
      pos = index*@slot
      parts.each do |data|
        raise IOError, 'short checkpoint write' unless @io.pwrite(data,pos) == data.bytesize
        pos += data.bytesize
      end
      index
    end

    def load(index,sizes)
      pos = index*@slot
      sizes.map do |bytes|
        data = @io.pread(bytes,pos)
        raise IOError, 'short checkpoint read' unless data.bytesize == bytes
        pos += bytes
        data
      end
    end

    # An unkeyed fork may still use a checkpoint held by the parked branch.
    def retain(index) = @lock.synchronize { @refs[index] += 1 }
    def release(index)
      @lock.synchronize do
        @refs[index] -= 1
        @free << index if @refs[index].zero?
      end
    end
    def close = @io.close
  end

  # Conversations parked in host RAM (or spill files), shared by every
  # replica of the model: one GPU parks a conversation, any GPU resumes it.
  # Entries are plain bytes in a layout that only depends on the model and
  # the server options, which all replicas share, so a conversation moves
  # between GPUs by being parked on one and resumed on the other.
  #
  # Each entry has one owner at a time: #claim removes the entry it returns.
  #
  # Shadows are copies of conversations that are still resident on a GPU
  # (background sync, PromptCache#sync_step). Only the cache that made one
  # uses it, when it parks that conversation; nobody claims it. They count
  # toward the byte budget but not toward the session count, and are the
  # first to go when room is needed.
  #
  # The byte budget is ram_mib, and may grow up to max_mib while the host
  # keeps more than a floor of memory available (MemAvailable); when it
  # does not, the store trims back toward ram_mib, oldest entries first.
  class SessionStore
    MEMINFO = '/proc/meminfo'
    # Grow past ram_mib only while this much host memory stays available.
    FLOOR_BYTES = 4*1024**3
    # Openings remembered while waiting for a second conversation to share one.
    SIGHTINGS = 256

    attr_reader :entries, :file_backed
    # DiskTier that keeps entries across restarts (--cache-disk), or nil.
    attr_accessor :disk
    # CacheStats for every replica sharing this store.
    attr_reader :stats

    def initialize(ram_mib: 8192, max_mib: ram_mib, storage: :ram, meminfo: MEMINFO)
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      raise ArgumentError, 'cache size limit must not be below the cache size' if max_mib < ram_mib
      @soft, @hard = ram_mib*1024**2, max_mib*1024**2
      @file_backed = storage == :file
      @meminfo = meminfo
      @entries = []
      @members = []
      @shadows = {}.compare_by_identity
      @pins = []
      @sightings = {}
      @lock = Monitor.new
      @stats = CacheStats.new
    end

    # Caches whose checkpoints share the budget with the parked entries.
    def register(cache) = @lock.synchronize { @members << cache unless @members.include?(cache) }

    # The spill file of file-backed storage, made on first use.
    def spill(slot_bytes = nil)
      @lock.synchronize do
        @spill ||= (SpillFile.new(slot_bytes) if slot_bytes)
        raise ArgumentError, 'replicas disagree on the checkpoint size' if slot_bytes && @spill.slot_bytes != slot_bytes
        @spill
      end
    end

    # Bytes the store may hold right now, checkpoints included.
    def budget
      return @soft if @hard == @soft
      available = memory_available
      available.nil? || available > FLOOR_BYTES ? @hard : @soft
    end

    def limit = @hard
    def parked_bytes = @lock.synchronize { @entries.sum(&:bytes) }

    # Host bytes of the checkpoints that other caches (replicas) hold for
    # their resident conversations.
    def checkpoint_bytes(except: nil)
      @lock.synchronize { @members.sum { |cache| cache.equal?(except) ? 0 : cache.checkpoint_bytes } }
    end

    def size = @lock.synchronize { @entries.size }

    # Pinned prefixes: openings shared by several conversations (a long
    # system prompt and tool list), saved at a checkpoint and restored by
    # any replica for any conversation that starts with them. Never claimed
    # away; the least recently used goes first beyond pins_limit.
    attr_reader :pins

    # A conversation reached a checkpoint at prefix (tokens), followed by
    # tokens hashing to next. True once another conversation, followed by
    # something else, did too and no pin holds this prefix yet: the caller
    # then pins it.
    def sighted(prefix, next_hash, limit)
      @lock.synchronize do
        return false if limit.zero? || @pins.any? { |pin| pin.tokens.size == prefix.size && pin.tokens == prefix }
        seen = (@sightings[[prefix.size, prefix.hash]] ||= [])
        seen << next_hash unless seen.include?(next_hash)
        @sightings.shift while @sightings.size > SIGHTINGS
        seen.size >= 2
      end
    end

    # Add a pin if it fits the budget (dropping shadows and older pins).
    def pin(entry, limit, cache)
      @lock.synchronize do
        @pins.delete_if { |pin| pin.tokens == entry.tokens }
        @pins << entry
        @sightings.delete([entry.tokens.size, entry.tokens.hash])
        while @pins.size > limit
          @pins.shift
          @stats.evicted('pin')
        end
        trim(Float::INFINITY, 0, cache)
        @pins.include?(entry)
      end
    end

    # The longest pin that ids start with, from more than min tokens up to
    # max, made for layout; it becomes the most recently used.
    def pin_for(ids, min, max, layout)
      @lock.synchronize do
        best = @pins.select { |pin| pin.tokens.size > min && pin.tokens.size <= max && pin.layout == layout &&
                                    ids[0, pin.tokens.size] == pin.tokens }.max_by { |pin| pin.tokens.size }
        @pins.push(@pins.delete(best)) if best
        best
      end
    end

    def shadow_bytes = @lock.synchronize { @shadows.each_key.sum(&:bytes) }
    def shadow?(shadow) = @lock.synchronize { @shadows.key?(shadow) }
    def add_shadow(shadow, cache) = @lock.synchronize { @shadows[shadow] = cache }

    # Let shadow hold extra more bytes, if they fit the budget without
    # dropping anything else. False if they do not or the shadow is gone.
    def grow_shadow(shadow, extra)
      @lock.synchronize do
        return false unless @shadows.key?(shadow)
        used = @entries.sum(&:bytes) + @shadows.each_key.sum(&:bytes) + @pins.sum(&:bytes) + checkpoint_bytes
        return false if used + extra > budget
        shadow.bytes += extra
        true
      end
    end

    # Remove shadow from the store for its cache to use. False if it was dropped.
    def take_shadow(shadow) = @lock.synchronize { !!@shadows.delete(shadow) }

    # Drop shadow (or every shadow of cache) and let its strings be reused.
    def drop_shadow(shadow, cache)
      @lock.synchronize { discard(shadow, cache) if @shadows.delete(shadow) }
    end

    def drop_shadows(cache)
      @lock.synchronize do
        mine = @shadows.select { |_, owner| owner.equal?(cache) }.keys
        mine.each { |shadow| drop_shadow(shadow, cache) }
      end
    end

    # Take the entry of key whose reusable prefix (the block's answer, nil
    # for none) is longest and beats min, out of the store.
    def claim(key, min, layout = nil)
      @lock.synchronize do
        best = nil
        position = min
        @entries.each do |entry|
          next unless entry.key == key && (layout.nil? || entry.layout.nil? || entry.layout == layout)
          n = yield entry
          best, position = entry, n if n && n > position
        end
        @entries.delete_if { |entry| entry.equal?(best) } if best
        best && [best, position]
      end
    end

    # Make room for an entry of bytes from cache (the one discarding) that
    # holds tokens for key. An older entry of the same key goes if it is an
    # earlier state of the same branch (it shares at least half of itself
    # with tokens); other branches of the key stay, up to BRANCHES in all.
    # Agents that share one key (a stage and the subagents it runs) each
    # keep their own history that way.
    def make_room(key, count, bytes, cache, tokens = nil)
      @lock.synchronize do
        if key
          mine = @entries.select { |entry| entry.key == key }
          stale = mine.select { |entry| tokens.nil? || SessionStore.same_branch?(entry.tokens, tokens) }
          stale += (mine - stale).first([mine.size - stale.size - (BRANCHES-1), 0].max)
          stale.each do |old|
            @entries.delete(old)
            discard(old, cache)
            @stats.evicted('replaced')
          end
        end
        trim(count, bytes, cache)
      end
    end

    # Histories kept per key in the store: one per agent sharing the key.
    BRANCHES = 4

    # Tokens a and b share from the start.
    def self.common_prefix(a, b)
      n = 0
      max = [a.size, b.size].min
      n += 1 while n < max && a[n] == b[n]
      n
    end

    # Whether newer continues old's conversation: it keeps at least half of old.
    def self.same_branch?(old, newer) = !old.empty? && common_prefix(old, newer)*2 >= old.size

    def add(entry) = @lock.synchronize { @entries << entry }

    # Drop the oldest entries until at most count remain and the entries
    # plus reserved bytes fit the budget. Shadows go first.
    def trim(count, reserved, cache)
      @lock.synchronize do
        limit = budget
        others = checkpoint_bytes(except: cache)
        held = -> { @entries.sum(&:bytes) + @shadows.each_key.sum(&:bytes) + @pins.sum(&:bytes) + reserved + others }
        while !@shadows.empty? && held.call > limit
          drop_shadow(@shadows.first.first, cache)
          @stats.evicted('shadow')
        end
        while !@entries.empty? && (@entries.size > count || held.call > limit)
          cause = @entries.size > count ? 'count' : 'bytes'
          entry = @entries.shift
          discard(entry, cache)
          @stats.evicted(cause, entry.key)
        end
        while !@pins.empty? && held.call > limit
          @pins.shift
          @stats.evicted('pin')
        end
      end
    end

    def discard(entry, cache)
      return if entry.is_a?(PromptCache::Shadow)
      cache&.recycle_parked(entry)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    # What the store holds now, for metrics.
    def occupancy
      @lock.synchronize do
        {parked_bytes: @entries.sum(&:bytes), parked_entries: @entries.size,
         shadow_bytes: @shadows.each_key.sum(&:bytes), shadow_entries: @shadows.size,
         pin_bytes: @pins.sum(&:bytes), pin_entries: @pins.size,
         checkpoint_bytes: checkpoint_bytes, budget_bytes: budget, limit_bytes: @hard, **(@disk ? @disk.occupancy : {})}
      end
    end

    # Pins written to disk by the last run, made for layout: added once.
    def restore_pins(layout, limit)
      return unless @disk && layout && limit.positive?
      @lock.synchronize do
        @pins_restored ||= {}
        return if @pins_restored[layout]
        @pins_restored[layout] = true
        @disk.take_pins(layout).each do |pin|
          @pins.delete_if { |old| old.tokens == pin.tokens }
          @pins << pin
          @pins.shift while @pins.size > limit
        end
        trim(Float::INFINITY, 0, nil)
      end
    end

    # Write the parked entries (newest first) and the pins to disk, until
    # the monotonic deadline. Returns how many were written.
    def persist(deadline)
      return 0 unless @disk
      entries, pins = @lock.synchronize { [@entries.reverse, @pins.dup] }
      written = 0
      (entries.map { |e| [e, 'parked'] } + pins.map { |p| [p, 'pin'] }).each do |entry, kind|
        break if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        # Spilled entries hold file offsets, not bytes.
        next unless entry.kv.is_a?(Array)
        written += 1 if @disk.save(entry, kind)
      end
      written
    end

    def close
      @lock.synchronize do
        discard(@entries.shift, nil) until @entries.empty?
        @shadows.clear
        @pins.clear
        @spill&.close
        @spill = nil
      end
    end

    private

    # MemAvailable in bytes, read at most once a second.
    def memory_available
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      return @available if @read_at && now - @read_at < 1
      @read_at = now
      @available = File.foreach(@meminfo).find { |line| line.start_with?('MemAvailable:') }&.split&.at(1)&.to_i&.*(1024)
    rescue SystemCallError
      @available = nil
    end
  end
end
