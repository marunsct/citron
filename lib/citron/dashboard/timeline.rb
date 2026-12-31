require_relative 'requests'

module Citron
  module Dashboard
    # Which request held which slot when, for a chart with one lane a slot.
    module Timeline
      extend self

      MOST_SECONDS = 6*3600
      # Blocks in an answer, the newest ones.
      BLOCKS = 2000
      # An answer is kept for half of one part in so many (Dashboard::Cache),
      # which is a few pixels.
      POINTS = 150
      # Shorter waits for a slot are no queue.
      WAIT_MS = 50

      # now, seconds: the end and the length of the time asked for.
      # requests: records, and what runs now in the same form, with running.
      # slots: [[GPU label, slots], ...] of the server as it is.
      #
      # Every time in the answer is in seconds after from. t of a block: it got
      # the slot, had its first turn, began to read its prompt, began to
      # generate, had its last token, ended. stalls: [at, seconds, cause].
      # queue: [[at, requests that wait from then on], ...].
      def build(now, seconds, requests, slots)
        from = now-seconds
        lanes = slots.flat_map { |gpu, n| Array.new(n) { |slot| [[gpu, slot], []] } }.to_h
        waits = []
        ran = requests.select { |r| r['arrived'] && Requests.terms(r) }
        ran.last(BLOCKS).each do |r|
          marks = marks(r, from)
          waited = r['queue_ms'].to_f-r['lost_ms'].to_f
          waits << [marks.first-waited/1000, marks.first] if waited >= WAIT_MS && marks.first.positive?
          next unless r['slot'] && marks.last.positive?
          # A slot of a server with other settings gets a lane of its own.
          (lanes[[r['gpu'] || slots.dig(0, 0), r['slot']]] ||= []) << block(r, marks)
        end
        {from: from.round(3), to: now.round(3), omitted: [ran.size-BLOCKS, 0].max,
         lanes: lanes.sort_by { |(gpu, slot), _| [slots.index { |label, _| label == gpu } || slots.size, gpu.to_s, slot] }
                     .map { |(gpu, slot), blocks| {gpu: gpu, slot: slot, blocks: blocks} },
         queue: queue(waits)}
      end

      private

      def marks(record, from)
        t = record['arrived']-from + (record['parse_ms'].to_f + record['queue_ms'].to_f)/1000
        [t, *[record['move_ms'].to_f + record['gpu_wait_ms'].to_f, *record.values_at('setup_ms', 'prefill_ms', 'decode_ms', 'tail_ms')].map { |ms| t += ms.to_f/1000 }]
      end

      def block(record, marks)
        {id: record['id'], key: record['key'], label: record['label'], status: record['status'], running: record['running'],
         t: marks.map { |t| t.round(2) },
         stalls: record['stalls']&.map { |at, ms, cause| [(marks[3]+at/1000).round(2), (ms/1000).round(2), cause] }}.compact
      end

      def queue(waits)
        waiting = 0
        waits.flat_map { |from, to| [[[from, 0.0].max, 1], [to, -1]] }.sort.chunk_while { |a, b| a.first == b.first }
             .map { |changes| [changes.first.first.round(2), waiting += changes.sum(&:last)] }
      end
    end
  end
end
