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
  # What the store hands out of an entry that stays (#donor, #persist) is a
  # copy of its struct, since #thin may give the entry fewer checkpoints.
  #
  # Shadows are copies of conversations that are still resident on a GPU
  # (background sync, PromptCache#sync_step). Only the cache that made one
  # uses it, when it parks that conversation; nobody claims it. They count
  # toward the byte budget but not toward the session count, and are the
  # first to go when room is needed.
  #
  # The byte budget is at most max_mib (ram_mib when no larger limit is
  # given), and never more than the host can spare: what the store holds
  # plus the memory the host has available (MemAvailable) above a floor.
  # Everything else the process and the host use counts against it, so the
  # store gives way when they grow, below ram_mib too: a smaller cache beats
  # a server the kernel kills for want of memory. #watch keeps the store
  # within the budget between requests and hands memory freed by
  # evictions back to the system.
  class SessionStore
    MEMINFO = '/proc/meminfo'
    STATUS = '/proc/self/status'
    # Leave at least this much host memory available, and FLOOR_SHARE of it.
    FLOOR_BYTES = 4*1024**3
    FLOOR_SHARE = 0.1
    # Once evictions have freed this many bytes, the watcher collects them
    # and returns the pages to the system.
    RELEASE_BYTES = 512*1024**2
    # Seconds between the watcher's checks.
    WATCH_SECONDS = 1.0
    # Openings remembered while waiting for a second conversation to share one.
    SIGHTINGS = 1024
    # Pins shorter than this are counted apart from longer ones, and up to
    # SMALL_PINS times the pin limit of them are kept: short openings (a
    # stage's instructions and tool list) are many and cheap.
    SMALL_PIN = 8192
    SMALL_PINS = 3

    # Most bytes of evicted conversations waiting to be written to the
    # disk tier (#overflow); beyond it they are dropped as before.
    OVERFLOW_PENDING = 4*1024**3

    attr_reader :entries, :file_backed
    # DiskTier that keeps entries across restarts (--cache-disk), or nil.
    attr_accessor :disk
    # With a disk tier: most bytes an hour of keyed conversations evicted
    # from RAM to write to it while the server runs, not only at shutdown
    # (#overflow); nil or 0 writes none. A conversation is hundreds of MB,
    # so this bounds what overflow costs the disk in wear.
    attr_accessor :overflow
    # CacheStats for every replica sharing this store.
    attr_reader :stats

    # park_thin: before dropping a conversation for room, drop checkpoints
    # of the oldest ones (#thin).
    def initialize(ram_mib: 8192, max_mib: ram_mib, storage: :ram, meminfo: MEMINFO, status: STATUS, park_thin: false)
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      raise ArgumentError, 'cache size limit must not be below the cache size' if max_mib < ram_mib
      @soft, @hard = ram_mib*1024**2, max_mib*1024**2
      @file_backed = storage == :file
      @meminfo, @status = meminfo, status
      @park_thin = park_thin && !@file_backed
      # Bytes that evictions freed, and those already handed back.
      @released = @returned = 0
      @entries = []
      @members = []
      @shadows = {}.compare_by_identity
      @pins = []
      @sightings = {}
      @released_keys = {}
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
      ceiling = memory_ceiling
      ceiling ? ceiling.clamp(0, @hard) : @hard
    end

    # Bytes held: parked entries, shadows, pins and every cache's checkpoints.
    def held_bytes
      @lock.synchronize { @entries.sum(&:bytes) + @shadows.each_key.sum(&:bytes) + @pins.sum(&:bytes) + checkpoint_bytes }
    end

    def limit = @hard
    def parked_bytes = @lock.synchronize { @entries.sum(&:bytes) }
    def pin_bytes = @lock.synchronize { @pins.sum(&:bytes) }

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
    # tokens hashing to next. True once another conversation did too and no
    # pin holds this prefix yet: the caller then pins it. Openings computed
    # for another layout do not count.
    #
    # A long opening takes one of few places, so there a conversation is what
    # its key says: one that is read again after a rewrite or an eviction is
    # still the same. Without a key, for a short opening, which agents of one
    # key may share, or while another request with the key is running, which
    # is another agent, it is what follows: two that go on differently are
    # two. So clients that send no key share openings as well, and one of
    # their conversations that is read again, longer by then, counts twice.
    def sighted(prefix, next_hash, limit, layout = nil, key = nil)
      @lock.synchronize do
        return false if limit.zero? || @pins.any? { |pin| pin.tokens.size == prefix.size && same_layout?(pin.layout, layout) && pin.tokens == prefix }
        seen = (@sightings[[prefix.size, prefix.hash, layout]] ||= [])
        who = small?(prefix) || key.nil? || @stats.several?(key) ? next_hash : key
        seen << who unless seen.include?(who)
        @sightings.shift while @sightings.size > SIGHTINGS
        seen.size >= 2 && takes_pin?(prefix.size, limit)
      end
    end

    # Whether a pin of size tokens that no client asked for would stay. Those
    # that one asked for go after it (#leaving), but leave it a place, unless
    # there is only one.
    def takes_pin?(size, limit)
      limit > 1 || size < SMALL_PIN || @lock.synchronize { @pins.none? { |pin| pin.origin == :asked && !small?(pin.tokens) } }
    end

    # A client asks for a pin that may be here already. Whether it is.
    def ask_pin(prefix, layout)
      @lock.synchronize { @pins.select { |pin| same_layout?(pin.layout, layout) && pin.tokens == prefix }.each { |pin| pin.origin = :asked }.any? }
    end

    # Whether a pin made for layout holds exactly prefix.
    def pinned?(prefix, layout) = @lock.synchronize { @pins.any? { |pin| same_layout?(pin.layout, layout) && pin.tokens == prefix } }

    # Add a pin if it fits the budget (dropping shadows and older pins).
    def pin(entry, limit, cache)
      @lock.synchronize do
        same, @pins = @pins.partition { |pin| same_layout?(pin.layout, entry.layout) && pin.tokens == entry.tokens }
        entry.origin = :asked if same.any? { |pin| pin.origin == :asked }
        @released += same.sum(&:bytes)
        @pins << entry
        @sightings.delete([entry.tokens.size, entry.tokens.hash, entry.layout])
        live = cache.respond_to?(:live_checkpoint_bytes) ? cache.live_checkpoint_bytes : 0
        drop_pins(limit) { @stats.evicted('pin') }
        trim(Float::INFINITY, live, cache)
        @pins.include?(entry)
      end
    end

    private def same_layout?(a, b) = a.nil? || b.nil? || a == b
    private def small?(tokens) = tokens.size < SMALL_PIN

    # Whether pin holds an earlier part of longer, up to a multiple of SPACING,
    # and was made there only because conversations passed it.
    private def on_the_way?(pin, longer)
      size = pin.tokens.size
      pin.origin.nil? && size >= SMALL_PIN && (size % PromptCache::SPACING).zero? && size < longer.tokens.size &&
        same_layout?(pin.layout, longer.layout) && longer.tokens.first(size) == pin.tokens
    end

    # Drop the least recently used pins beyond limit long ones and
    # SMALL_PINS*limit short ones (under the lock), yielding for each.
    private def drop_pins(limit)
      [[false, limit], [true, limit*SMALL_PINS]].each do |small, most|
        group = @pins.select { |pin| small?(pin.tokens) == small }
        next if group.size <= most
        leaving(group, most).first(group.size-most).each do |pin|
          @pins.delete(pin)
          @released += pin.bytes
          yield pin if block_given?
        end
      end
    end

    # pins in the order in which they make way for others when most may stay.
    # First those inside a longer one that were made on the way to it
    # (PromptCache#maybe_pin): who starts with all of the longer one needs
    # none of them. Then the others that the server made, then those that a
    # client asked for; the least recently used first each time. One place is
    # not a client's to keep, so that the server can still pin for others.
    private def leaving(pins, most)
      kept = pins.select { |pin| pin.origin == :asked }.last([most-1, 1].max)
      own = pins.reject { |pin| kept.any? { |other| other.equal?(pin) } }
      inside, rest = own.partition { |pin| pins.any? { |longer| on_the_way?(pin, longer) } }
      inside + rest + kept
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
      @lock.synchronize do
        next unless @shadows.delete(shadow)
        discard(shadow, cache)
        @released += shadow.bytes
      end
    end

    def drop_shadows(cache)
      @lock.synchronize do
        mine = @shadows.select { |_, owner| owner.equal?(cache) }.keys
        mine.each { |shadow| drop_shadow(shadow, cache) }
      end
    end

    # Make the parked conversations of key the last that #trim evicts.
    def evict_last(key)
      @lock.synchronize do
        wanted, others = @entries.partition { |entry| entry.key == key }
        @entries = others + wanted unless wanted.empty?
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

    # Keys remembered as released.
    RELEASED = 4096

    # The conversations of keys are finished: drop their entries, background
    # copies and disk entries, and remember the keys (#released?) until a
    # request uses them again. Returns how many histories went, and the host
    # bytes they held.
    def release(keys)
      @lock.synchronize do
        keys.each do |key|
          @released_keys.delete(key)
          @released_keys[key] = true
        end
        @released_keys.shift while @released_keys.size > RELEASED
        mine = @entries.select { |entry| keys.include?(entry.key) }
        @entries.reject! { |entry| keys.include?(entry.key) }
        copies = @shadows.keys.select { |shadow| keys.include?(shadow.key) }
        copies.each { |shadow| drop_shadow(shadow, nil) }
        mine.each { |entry| discard(entry, nil) }
        @stats.count(:releases)
        {released: mine.size + (@disk ? @disk.release(keys) : 0), bytes: (mine + copies).sum { |held| held.bytes.to_i }}
      end
    end

    # Whether key was released and no request used it since.
    def released?(key) = !key.nil? && @lock.synchronize { @released_keys.key?(key) }
    def unrelease(key) = @lock.synchronize { @released_keys.delete(key) }

    # Histories kept per key in the store: one per agent sharing the key.
    BRANCHES = 4

    # Tokens a and b share from the start, compared in blocks: 100K tokens
    # one by one take 3 ms of Ruby, during which no other thread runs.
    def self.common_prefix(a, b)
      n = 0
      max = [a.size, b.size].min
      n += PREFIX_BLOCK while n + PREFIX_BLOCK <= max && a[n, PREFIX_BLOCK] == b[n, PREFIX_BLOCK]
      n += 1 while n < max && a[n] == b[n]
      n
    end
    PREFIX_BLOCK = 512

    # A newer history replaces an older one only if it loses at most this
    # much of it (and at most half): what a resume would then recompute.
    BRANCH_TAIL = 8192

    # Whether newer continues old's conversation. Agents that share a key
    # and a long opening are branches of their own.
    def self.same_branch?(old, newer) = !old.empty? && continued?(old.size, common_prefix(old, newer))

    # The same, of a history of size tokens whose first common are shared.
    def self.continued?(size, common) = common*2 >= size && size - common <= BRANCH_TAIL

    def add(entry) = @lock.synchronize { @entries << entry }

    # The parked conversation of another key (than key), or with siblings
    # also of the same one, to copy an opening from (PromptCache#adopt): the
    # block gives the position each entry could serve from, or nil; the
    # entry with the furthest position past min wins. Unlike #claim the
    # entry stays, for its own conversation to resume.
    def donor(key, min, layout = nil, siblings: false)
      @lock.synchronize do
        best = nil
        position = min
        @entries.each do |entry|
          next if (entry.key == key && !siblings) || !(layout.nil? || entry.layout.nil? || entry.layout == layout)
          n = yield entry
          best, position = entry, n if n && n > position
        end
        best && [best.dup, position]
      end
    end

    # The caches that share this store (one per GPU).
    def members = @lock.synchronize { @members.dup }

    # Drop the oldest entries until at most count remain and the entries
    # plus reserved bytes fit the budget. Shadows go first.
    def trim(count, reserved, cache)
      @lock.synchronize do
        limit = budget
        # reserved covers the live slot of cache, not its other slots.
        others = checkpoint_bytes(except: cache)
        others += cache.idle_checkpoint_bytes if cache.respond_to?(:idle_checkpoint_bytes)
        held = -> { @entries.sum(&:bytes) + @shadows.each_key.sum(&:bytes) + @pins.sum(&:bytes) + reserved + others }
        while !@shadows.empty? && held.call > limit
          drop_shadow(@shadows.first.first, cache)
          @stats.evicted('shadow')
        end
        @entries.each { |entry| held.call > limit ? thin(entry) : break } if @park_thin
        while !@entries.empty? && (@entries.size > count || held.call > limit)
          cause = @entries.size > count ? 'count' : 'bytes'
          entry = @entries.shift
          discard(entry, cache) unless overflow(entry)
          @stats.evicted(cause, entry.key, entry.tokens.size)
        end
        while !@pins.empty? && held.call > limit
          pin = leaving(@pins, @pins.size).first
          @pins.delete_if { |other| other.equal?(pin) }
          @released += pin.bytes
          @stats.evicted('pin')
        end
      end
    end

    # Leave entry its end, its two newest checkpoints and those of the coarse
    # grid that distance alone would keep (PromptCache.thin_checkpoints): a
    # returning turn still finds its way back near the end. Each one less
    # frees a recurrent state, the bytes of some 5,000 tokens' rows.
    private def thin(entry)
      bytes = entry.layout&.first or return
      # One at the end is the end state itself, and costs nothing.
      positions = entry.checkpoints.keys.sort - [entry.tokens.size]
      keep = positions.last(2) | PromptCache.thin_checkpoints(positions.select { |n| (n % PromptCache::SPACING).zero? }, entry.tokens.size)
      dropped = positions.size - keep.size
      return if dropped.zero?
      # A new table: another thread may be reading the old one (#donor).
      entry.checkpoints = entry.checkpoints.reject { |n, _| positions.include?(n) && !keep.include?(n) }
      entry.bytes -= dropped*bytes
      @released += dropped*bytes
      @stats.count(:thinned_checkpoints, dropped)
    end

    # Hand an evicted keyed conversation to a background thread that writes
    # it to the disk tier, where a later request of its key claims it
    # (PromptCache#select_session) instead of prefilling. False when it is
    # not written: no disk tier or overflow off, no key, spilled storage,
    # too many bytes already waiting, or this hour's allowance spent.
    def overflow(entry)
      return false unless @overflow.to_i.positive? && @disk && entry.key && entry.kv.is_a?(Array) && !@closed
      @lock.synchronize do
        return false if @overflow_queue&.closed? || @overflow_pending.to_i + entry.bytes.to_i > OVERFLOW_PENDING
        now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        @overflow_hour, @overflow_written = now, 0 if !@overflow_hour || now - @overflow_hour >= 3600
        return false if @overflow_written + entry.bytes.to_i > @overflow
        @overflow_written += entry.bytes.to_i
        @overflow_pending = @overflow_pending.to_i + entry.bytes.to_i
        @overflow_queue ||= Queue.new
        @overflow_thread ||= Thread.new do
          Thread.current.name = 'citron-cache-overflow'
          while (pending = @overflow_queue.pop)
            begin
              @stats.count(:disk_overflows) if !released?(pending.key) && @disk.save(pending, 'parked')
            rescue StandardError => e
              warn "citron: could not write an evicted conversation to disk: #{e.message}"
            ensure
              @lock.synchronize do
                @overflow_pending -= pending.bytes.to_i
                @released += pending.bytes.to_i
              end
            end
          end
        end
        @overflow_queue << entry
      end
      true
    end

    # Bytes of evicted conversations still waiting for the disk.
    def overflow_pending = @lock.synchronize { @overflow_pending.to_i }

    # Wait until the evicted conversations waiting for the disk are written.
    def flush_overflow
      thread = @lock.synchronize do
        @overflow_queue&.close
        @overflow_thread
      end
      thread&.join
    end

    # Its strings are garbage once the caller lets go of entry: the watcher
    # counts them toward RELEASE_BYTES.
    def discard(entry, cache)
      return if entry.is_a?(PromptCache::Shadow)
      @lock.synchronize { @released += entry.bytes.to_i }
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
         checkpoint_bytes: checkpoint_bytes, budget_bytes: budget, limit_bytes: @hard,
         **memory, **(@disk ? @disk.occupancy : {})}
      end
    end

    # Check the budget every interval seconds on a thread of its own: the
    # store shrinks when the host runs short of memory even while no request
    # parks anything, and memory that evictions freed goes back to the system.
    def watch(interval = WATCH_SECONDS)
      @lock.synchronize do
        return if @watcher || @closed
        @wake = Queue.new
        @watcher = Thread.new do
          Thread.current.name = 'citron-cache' if Thread.current.respond_to?(:name=)
          until @wake.pop(timeout: interval)
            begin
              relieve
            rescue StandardError => e
              warn "citron: prompt cache memory check failed: #{e.message}"
            end
          end
        end
      end
    end

    # Trim to the budget if the store holds more, then release freed memory.
    # Returns the bytes trimmed away.
    def relieve
      trimmed = @lock.synchronize do
        before = held_bytes
        limit = budget
        next 0 if before <= limit
        trim(Float::INFINITY, 0, nil)
        after = held_bytes
        report_pressure(before, after, limit)
        before - after
      end
      # Right away after a trim, so that the next reading of MemAvailable
      # sees the memory back and the store does not shrink again for it.
      release_memory(force: trimmed.positive?)
      trimmed
    end

    # Collect garbage and return free heap pages to the system once enough
    # was freed (or when forced). True if it did.
    def release_memory(force: false)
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

    # Pins written to disk by the last run, made for layout: added once.
    def restore_pins(layout, limit)
      return unless @disk && layout && limit.positive?
      @lock.synchronize do
        @pins_restored ||= {}
        return if @pins_restored[layout]
        @pins_restored[layout] = true
        @disk.take_pins(layout).each do |pin|
          @pins.delete_if { |old| same_layout?(old.layout, pin.layout) && old.tokens == pin.tokens }
          @pins << pin
        end
        drop_pins(limit)
        trim(Float::INFINITY, 0, nil)
      end
    end

    # Write the parked entries (newest first) and the pins to disk, until
    # the monotonic deadline. Returns how many were written.
    def persist(deadline)
      return 0 unless @disk
      entries, pins = @lock.synchronize { [@entries.reverse.map(&:dup), @pins.dup] }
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
      flush_overflow
      watcher = @lock.synchronize do
        @closed = true
        @wake&.push(:close)
        @watcher
      end
      watcher&.join
      @lock.synchronize do
        discard(@entries.shift, nil) until @entries.empty?
        @shadows.clear
        @pins.clear
        @spill&.close
        @spill = nil
      end
    end

    private

    # Most bytes the store could hold without taking the host below its
    # floor, from what it held when MemAvailable was read (at most once a
    # second); nil when the host does not say.
    def memory_ceiling
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      return @ceiling if @read_at && now - @read_at < 1
      @read_at = now
      info = meminfo
      @floor = info[:total] && [FLOOR_BYTES, (info[:total]*FLOOR_SHARE).to_i].max
      @ceiling = info[:available] && held_bytes + info[:available] - (@floor || FLOOR_BYTES)
    end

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

    # The process's anonymous memory (RssAnon) and the host's, for metrics.
    def memory
      anon = File.foreach(@status).find { |line| line.start_with?('RssAnon:') }&.split&.at(1)&.to_i&.*(1024)
      info = meminfo
      {process_anon_bytes: anon, host_available_bytes: info[:available], host_floor_bytes: @floor}.compact
    rescue SystemCallError
      {}
    end

    # Say why the store shrank, at most once a minute.
    def report_pressure(before, after, limit)
      now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      return if @reported_at && now - @reported_at < 60
      @reported_at = now
      # The budget is below the limit only when host memory is what binds.
      why = limit < @hard ? 'host memory is low' : 'prompt cache over its limit'
      warn format('citron: %s; prompt cache trimmed from %.1f to %.1f GiB (budget now %.1f GiB, limit %.1f GiB)',
                  why, before/1024.0**3, after/1024.0**3, limit/1024.0**3, @hard/1024.0**3)
    end
  end
end
