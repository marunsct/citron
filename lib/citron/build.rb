require 'json'

module Citron
  # What this server runs: rounding has depended on compiler versions before,
  # so these are the first thing to compare when a result changes.
  module Build
    ROOT = File.expand_path('../..', __dir__)
    FILE = 'build/build-info.json'

    # commit: the checkout's now, as Ruby code runs from it without a build;
    # built: the commit that the extension was built from; glslc: what
    # compiled the shaders. Those not known are left out.
    def self.facts(root = ROOT)
      built = JSON.parse(File.read(File.join(root, FILE)), symbolize_names: true) rescue {}
      {commit: commit(root) || built[:commit], built: built[:commit], glslc: built[:glslc], ruby: RUBY_VERSION}.compact
    end

    # Add to the facts of the build (rake native and rake shaders).
    def self.record(root = ROOT, **facts)
      file = File.join(root, FILE)
      known = JSON.parse(File.read(file), symbolize_names: true) rescue {}
      File.write(file, JSON.pretty_generate(known.merge(facts).compact) << "\n")
    end

    # The checkout's commit, with -dirty if files differ from it; nil
    # outside a git checkout.
    def self.commit(root = ROOT)
      return unless File.exist?(File.join(root, '.git'))
      # A hook's variables may name another repository.
      text = IO.popen([{'GIT_DIR' => nil, 'GIT_WORK_TREE' => nil, 'GIT_INDEX_FILE' => nil}, 'git', '-C', root, 'describe', '--always', '--dirty', '--exclude=*', '--abbrev=12', err: File::NULL], &:read).strip
      text unless text.empty?
    rescue SystemCallError
      nil
    end

    def self.describe(facts = BUILD)
      text = +"commit #{facts[:commit] || 'unknown'}"
      text << " (extension built at #{facts[:built]})" if facts[:built] && facts[:built] != facts[:commit]
      text << ", glslc #{facts[:glslc]}" if facts[:glslc]
      text << ", Ruby #{facts[:ruby]}"
    end
  end

  BUILD = Build.facts.freeze
end
