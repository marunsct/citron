require 'fileutils'

module Citron
  # Parked conversations and pinned openings kept on disk (--cache-disk), so
  # that the prompt cache survives a restart. The server writes what the
  # store holds, and the conversations resident on the GPUs, when it shuts
  # down; after it starts again, a request whose conversation is on disk
  # loads it instead of prefilling. Entries expire after ttl and the oldest
  # go first beyond max_mib.
  #
  # Each entry is two files: <id>.meta (key, tokens, checkpoint positions,
  # layout, sizes, written at) and <id>.data (the KV rows and recurrent
  # states). Only the small .meta files are read at startup. An entry is
  # only used by a server with the same fingerprint (the model and drafter
  # files and the cache format), and for the same layout (PromptCache#layout).
  class DiskTier
    # 3: entries saved before could hold another request's rows (pins).
    # 4: prompt tails of 1024 and 2048 rows round differently (the packed
    # mixer-down), so older rows no longer match what this version computes.
    FORMAT = 4

    # Large strings (KV rows, recurrent states) are written as they are
    # after a Marshal header that holds the rest, so that saving a
    # conversation does not copy its hundreds of MB into one string first.
    module Blobs
      MIN = 4096
      Ref = Struct.new(:index, :size)

      def self.cut(value, blobs)
        case value
        when String
          return value if value.bytesize < MIN
          blobs << value
          Ref.new(blobs.size-1, value.bytesize)
        when Array then value.map { |v| cut(v, blobs) }
        when Hash then value.to_h { |k, v| [k, cut(v, blobs)] }
        else value
        end
      end

      # Read the blobs in the order cut met them.
      def self.paste(value, io)
        case value
        when Ref
          data = io.read(value.size)
          raise IOError, 'short prompt cache entry' unless data && data.bytesize == value.size
          data
        when Array then value.map { |v| paste(v, io) }
        when Hash then value.to_h { |k, v| [k, paste(v, io)] }
        else value
        end
      end
    end
    # What a match needs before the data is read: as a PromptCache::Parked,
    # its checkpoint table only names the positions.
    Meta = Struct.new(:id, :kind, :key, :tokens, :checkpoints, :layout, :bytes, :file_bytes, :saved_at, :prompt_end, :origin)
    # Fields every version of FORMAT has; a .meta file holds the others by
    # name after them, so that servers before and after a change read both.
    FIELDS = 9

    attr_reader :dir

    def initialize(dir, max_mib:, ttl_hours:, fingerprint:, clock: -> { Time.now.to_f })
      raise ArgumentError, 'cache-disk-size must be positive' unless max_mib.positive?
      raise ArgumentError, 'cache-disk-ttl must be positive' unless ttl_hours.positive?
      @dir, @max, @ttl, @fingerprint, @clock = dir, max_mib*1024**2, ttl_hours*3600.0, fingerprint, clock
      FileUtils.mkdir_p(@dir)
      @lock = Mutex.new
      @index = {}
      @counter = 0
      scan
    end

    def size = @lock.synchronize { @index.size }
    def bytes = @lock.synchronize { @index.each_value.sum(&:file_bytes) }
    def occupancy = @lock.synchronize { {disk_bytes: @index.each_value.sum(&:file_bytes), disk_entries: @index.size} }

    # Write entry (a PromptCache::Parked) as kind 'parked' or 'pin'. An
    # older entry of the same key that the new one continues is replaced,
    # as SessionStore#make_room does. False if it could not be written.
    def save(entry, kind = 'parked')
      id = next_id
      blobs = []
      header = Marshal.dump(Blobs.cut([entry.kv, entry.target, entry.draft, entry.checkpoints], blobs))
      size = 8 + header.bytesize + blobs.sum(&:bytesize)
      meta = Meta.new(id, kind, entry.key, entry.tokens.pack('l<*'), entry.checkpoints.keys, entry.layout, entry.bytes,
                      size, @clock.call, entry.prompt_end, entry.origin)
      return false if size > @max
      write(path(id, 'data'), [header.bytesize].pack('Q<'), header, *blobs)
      write(path(id, 'meta'), Marshal.dump([FORMAT, @fingerprint, meta.to_a.first(FIELDS), {prompt_end: meta.prompt_end, origin: meta.origin}]))
      meta.tokens = entry.tokens.dup
      meta.checkpoints = meta.checkpoints.to_h { |n| [n, nil] }
      @lock.synchronize do
        if kind == 'parked' && entry.key
          # A shutdown saves the newest first: never drop a longer history.
          @index.values.select do |m|
            m.kind == kind && m.key == entry.key && m.tokens.size <= meta.tokens.size && SessionStore.same_branch?(m.tokens, meta.tokens)
          end.each { |m| remove(m) }
        end
        if kind == 'pin'
          @index.values.select { |m| m.kind == 'pin' && m.layout == meta.layout && m.tokens == meta.tokens }.each { |m| remove(m) }
        end
        @index[id] = meta
        expire
        remove(@index.values.min_by(&:saved_at)) while @index.each_value.sum(&:file_bytes) > @max
      end
      true
    rescue SystemCallError, IOError => e
      warn "citron: could not write a prompt cache entry to #{@dir}: #{e.message}"
      [path(id, 'data'), path(id, 'meta')].each { |f| File.delete(f) if File.exist?(f) } if id
      false
    end

    # Load and remove the parked entry of key whose reusable prefix (the
    # block's answer for its Meta, nil for none) is longest and beats min.
    # Returns [entry, position, meta], or nil.
    def claim(key, min, layout)
      best = nil
      position = min
      @lock.synchronize do
        expire
        @index.each_value do |meta|
          next unless meta.kind == 'parked' && meta.key == key && meta.layout == layout
          n = yield meta
          best, position = meta, n if n && n > position
        end
        @index.delete(best.id) if best
      end
      return unless best
      entry = load(best)
      entry && [entry, position, best]
    end

    # Drop the parked entries of keys; returns how many.
    def release(keys)
      @lock.synchronize do
        mine = @index.values.select { |m| m.kind == 'parked' && keys.include?(m.key) }
        mine.each { |m| remove(m) }
        mine.size
      end
    end

    # Load and remove every pin made for layout, most recent last.
    def take_pins(layout)
      metas = @lock.synchronize do
        expire
        mine = @index.values.select { |m| m.kind == 'pin' && m.layout == layout }.sort_by(&:saved_at)
        mine.each { |m| @index.delete(m.id) }
      end
      metas.filter_map { |m| load(m) }
    end

    def prune = @lock.synchronize { expire }

    private

    def path(id, ext) = File.join(@dir, "#{id}.#{ext}")

    def next_id
      @lock.synchronize { format('%d-%d-%04d', (@clock.call*1000).to_i, Process.pid, (@counter += 1) % 10_000) }
    end

    def write(file, *parts)
      tmp = "#{file}.tmp"
      File.open(tmp, File::WRONLY|File::CREAT|File::TRUNC, 0600) do |io|
        io.binmode
        parts.each { |part| io.write(part) }
      end
      File.rename(tmp, file)
    end

    def load(meta)
      kv, target, draft, checkpoints = File.open(path(meta.id, 'data'), 'rb') do |io|
        header = Marshal.load(io.read(io.read(8).unpack1('Q<')))
        Blobs.paste(header, io)
      end
      PromptCache::Parked.new(meta.key, meta.tokens, kv, target, draft, checkpoints, meta.bytes, true, meta.layout, meta.prompt_end, meta.origin)
    rescue StandardError => e
      warn "citron: could not read prompt cache entry #{meta.id}: #{e.message}"
      nil
    ensure
      delete_files(meta.id)
    end

    def remove(meta)
      return unless meta
      @index.delete(meta.id)
      delete_files(meta.id)
    end

    def delete_files(id)
      %w[meta data].each do |ext|
        File.delete(path(id, ext))
      rescue Errno::ENOENT
        nil
      end
    end

    def expire
      now = @clock.call
      @index.values.select { |m| now - m.saved_at > @ttl }.each { |m| remove(m) }
    end

    # Index the .meta files; drop entries that are expired, from another
    # model or format, unreadable or without data, and stray files.
    def scan
      Dir.glob(File.join(@dir, '*.tmp')).each { |f| File.delete(f) rescue nil }
      Dir.glob(File.join(@dir, '*.meta')).each do |file|
        id = File.basename(file, '.meta')
        begin
          format_version, fingerprint, fields, more = Marshal.load(File.binread(file))
          raise 'other model or format' unless format_version == FORMAT && fingerprint == @fingerprint
          meta = Meta.new(*fields.first(FIELDS), more&.dig(:prompt_end), more&.dig(:origin))
          raise 'no data' unless File.file?(path(id, 'data'))
          meta.tokens = meta.tokens.unpack('l<*')
          meta.checkpoints = meta.checkpoints.to_h { |n| [n, nil] }
          @index[id] = meta
        rescue StandardError
          delete_files(id)
        end
      end
      known = @index.keys
      Dir.glob(File.join(@dir, '*.data')).each do |file|
        File.delete(file) unless known.include?(File.basename(file, '.data'))
      end
      expire
      remove(@index.values.min_by(&:saved_at)) while @index.each_value.sum(&:file_bytes) > @max
    end
  end
end
