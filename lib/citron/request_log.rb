require 'fileutils'
require 'json'

module Citron
  # A record of every finished request, and a snapshot of the server each
  # minute, kept for the last `hours` hours (default 24): in memory, for
  # the dashboard and GET /stats, and, with a directory, in hourly JSONL
  # files that outlive restarts (requests-YYYYMMDD-HH.jsonl, UTC hours).
  # Files older than the retention are deleted; at startup the records
  # still inside it are read back, so the dashboard keeps its history.
  #
  # With a directory it can also copy the server's own log (stderr) to
  # hourly server-YYYYMMDD-HH.log files with the same retention (#tee).
  class RequestLog
    DEFAULT_HOURS = 24
    # Records kept in memory, at most (about 1 KB each).
    MEMORY_LIMIT = 200_000
    SNAPSHOT_SECONDS = 60
    # The v of the records written now. Those without one lack the time
    # fields of docs/observability.md, which came with 2.
    VERSION = 2
    PATTERN = /\A(requests|server)-(\d{8})-(\d{2})\.(jsonl|log)\z/

    attr_reader :dir, :hours
    # Requests added since the start: it moves when there is something new.
    attr_reader :added

    def initialize(dir = nil, hours: DEFAULT_HOURS, clock: -> { Time.now })
      raise ArgumentError, 'request log hours must be positive' unless hours.is_a?(Numeric) && hours.positive?
      @dir, @hours, @clock = dir, hours, clock
      @lock = Mutex.new
      @records = []
      @added = 0
      @files = {}
      return unless dir
      FileUtils.mkdir_p(dir)
      prune_files
      load_files
    end

    def retention = @hours * 3600.0

    # Add a record (a Hash with symbol or string keys). :t, the time in
    # epoch seconds, is set if missing; :type defaults to "request".
    def add(record)
      record = {t: now.to_f.round(3), type: 'request'}.merge(record)
      line = JSON.generate(record)
      # Round trip: what memory holds reads like what a restart loads.
      record = JSON.parse(line)
      @lock.synchronize do
        @records << record
        @added += 1 if record['type'] == 'request'
        # Records arrive in time order, but for the odd race between threads.
        @records.sort_by! { |r| r['t'] } if @records.size > 1 && @records[-2]['t'] > record['t']
        trim
        write('requests', 'jsonl', line + "\n")
      end
      record
    rescue StandardError => e
      warn "citron: could not log a request: #{e.message}"
      nil
    end

    # Records of type (all types when nil) at or after since (epoch
    # seconds), oldest first, at most limit (the newest ones). after: only
    # those behind the request with this id; nil if it is not here (any more).
    def records(since: nil, type: nil, limit: nil, after: nil)
      cutoff = since || now.to_f - retention
      list = @lock.synchronize do
        from = @records.bsearch_index { |r| r['t'] >= cutoff } || @records.size
        if after
          index = @records.rindex { |r| r['id'] == after } or return
          from = [from, index+1].max
        end
        @records[from..]
      end
      list = list.select { |r| r['type'] == type } if type
      limit ? list.last(limit) : list
    end

    # The request with this id, or the newest that its client called so, or nil.
    def find(id)
      list = @lock.synchronize { @records.dup }
      list.reverse_each.find { |r| r['id'] == id } || list.reverse_each.find { |r| r['client_id'] == id }
    end

    # When the first record was written, in epoch seconds, or nil.
    def oldest = @lock.synchronize { @records.first&.fetch('t') }

    def size = @lock.synchronize { @records.size }

    # Write lines to hourly server-*.log files too (see Tee).
    def tee(io) = @dir ? Tee.new(io, self) : io

    def server_log(text)
      @lock.synchronize { write('server', 'log', text) }
    rescue StandardError
      nil
    end

    # Take a snapshot every `seconds` on a thread of its own, from the
    # block's hash, until #close. sample, when given, is called every `every`
    # seconds there too.
    def snapshots(seconds = SNAPSHOT_SECONDS, every: seconds, sample: nil, &block)
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }
      @snapshot_thread = Thread.new do
        Thread.current.name = 'citron-stats' if Thread.current.respond_to?(:name=)
        due = clock.call + seconds
        until @closed
          sleep [every, due - clock.call].min.clamp(0.001..)
          break if @closed
          begin
            sample&.call
          rescue StandardError => e
            # Not each time: this may go on for days.
            warn "citron: could not read the server's sensors: #{e.message}" unless @sample_failed
            @sample_failed = true
          end
          next if clock.call < due
          due += seconds
          begin
            add(type: 'snapshot', **block.call)
          rescue StandardError => e
            warn "citron: could not take a stats snapshot: #{e.message}"
          end
        end
      end
    end

    def close
      @closed = true
      @snapshot_thread&.wakeup rescue nil
      @snapshot_thread&.join(1)
      @lock.synchronize { @files.each_value { |_, file| file.close unless file.closed? }; @files.clear }
    end

    # An IO-like stand-in for $stderr: everything goes to io as before, and
    # each line also to the log's hourly server file.
    class Tee
      def initialize(io, log)
        @io, @log = io, log
      end

      def write(*parts)
        text = parts.join
        @io.write(text)
        @log.server_log(text)
        text.bytesize
      end

      def <<(text) = write(text.to_s).then { self }
      def print(*parts) = write(*parts).then { nil }
      def puts(*lines) = write(*(lines.empty? ? ["\n"] : lines.flatten.map { |l| l.to_s.end_with?("\n") ? l.to_s : "#{l}\n" })).then { nil }
      def flush = @io.flush.then { self }
      def sync = true
      def sync=(_value); end
      def fileno = @io.fileno
      def tty? = @io.tty?
      alias isatty tty?
      def method_missing(name, ...) = @io.respond_to?(name) ? @io.public_send(name, ...) : super
      def respond_to_missing?(name, all = false) = @io.respond_to?(name, all) || super
    end

    private

    def now = @clock.call

    def trim
      cutoff = now.to_f - retention
      drop = @records.bsearch_index { |r| r['t'] >= cutoff } || @records.size
      drop = [drop, @records.size - MEMORY_LIMIT].max
      @records.shift(drop) if drop.positive?
    end

    # Under @lock: append to this hour's file of kind, opening it (and
    # pruning old files) when the hour changes.
    def write(kind, ext, text)
      return unless @dir
      stamp = now.utc.strftime('%Y%m%d-%H')
      current, file = @files[kind]
      if current != stamp
        file&.close
        file = File.open(File.join(@dir, "#{kind}-#{stamp}.#{ext}"), 'a')
        file.sync = true
        @files[kind] = [stamp, file]
        prune_files
      end
      file.write(text)
    end

    # Delete hourly files that ended before the retention window.
    def prune_files
      cutoff = now.to_f - retention
      Dir.each_child(@dir) do |name|
        next unless (m = PATTERN.match(name))
        hour_end = Time.utc(m[2][0, 4].to_i, m[2][4, 2].to_i, m[2][6, 2].to_i, m[3].to_i).to_f + 3600
        File.delete(File.join(@dir, name)) if hour_end < cutoff
      rescue StandardError
        next
      end
    end

    def load_files
      cutoff = now.to_f - retention
      loaded = Dir.children(@dir).grep(/\Arequests-\d{8}-\d{2}\.jsonl\z/).sort.flat_map do |name|
        File.foreach(File.join(@dir, name)).filter_map do |line|
          record = JSON.parse(line)
          record if record.is_a?(Hash) && record['t'].is_a?(Numeric) && record['t'] >= cutoff
        rescue JSON::ParserError
          nil
        end
      end
      @records = loaded.sort_by { |r| r['t'] }.last(MEMORY_LIMIT)
    end
  end
end
