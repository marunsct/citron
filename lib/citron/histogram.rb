module Citron
  # Counts of values by fixed bounds, as a Prometheus histogram, for each set
  # of label values. Not for use from several threads at once.
  class Histogram
    SECONDS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80, 160, 320, 640].freeze
    TOKENS = [256, 1024, 4096, 8192, 16_384, 32_768, 65_536, 131_072, 170_000].freeze
    RATES = [10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 300].freeze

    Series = Struct.new(:counts, :sum)

    attr_reader :bounds

    # bounds: ascending upper bounds, each part of its bucket. labelled: its
    # values come with labels.
    def initialize(bounds, labelled: false)
      raise ArgumentError, 'bounds must ascend' unless !bounds.empty? && bounds.each_cons(2).all? { |a, b| a < b }
      @bounds = bounds
      @series = {}
      @labelled = labelled
    end

    def add(value, labels = {})
      series = @series[labels] ||= Series.new(Array.new(@bounds.size+1, 0), 0.0)
      series.counts[@bounds.bsearch_index { |bound| value <= bound } || @bounds.size] += 1
      series.sum += value
    end

    # [[suffix, labels, value], ...] of the text exposition. One without
    # labels reports zeros before its first value; of one with labels, that
    # would be a series that ends once there is a value.
    def samples
      all = @series.empty? && !@labelled ? {{} => Series.new(Array.new(@bounds.size+1, 0), 0.0)} : @series
      all.flat_map do |labels, series|
        total = 0
        buckets = [*@bounds, '+Inf'].zip(series.counts).map { |bound, n| ['_bucket', labels.merge(le: bound), total += n] }
        [*buckets, ['_sum', labels, series.sum.round(4)], ['_count', labels, total]]
      end
    end
  end
end
