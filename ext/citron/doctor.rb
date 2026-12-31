require 'open3'
require 'tmpdir'

module Citron
  # rake doctor: is everything the build needs here, and of the right version?
  # Every check runs the tool it is about, because names and version numbers
  # do not tell what a distribution's package can do.
  class Doctor
    RUBY = '3.2'
    GEMS = %w[webrick minitest rake].freeze
    SUBMODULES = %w[deps/llama.cpp deps/qwen4-langfix].freeze
    # What a dozen of Citron's shaders ask for first.
    PROBE = "#version 450\n#extension GL_EXT_integer_dot_product : require\n" \
            "layout(local_size_x = 1) in;\nvoid main() {}\n".freeze
    # ok: true, false, or nil when there is nothing to check against.
    Check = Struct.new(:name, :ok, :message)

    def initialize(root, env: {})
      # A hook's variables may name another repository.
      @root, @env = root, {'GIT_DIR' => nil, 'GIT_WORK_TREE' => nil, 'GIT_INDEX_FILE' => nil}.merge(env)
    end

    def checks = [ruby, gems, *SUBMODULES.map { |path| submodule(path) }, vulkan, glslc]

    def ruby
      Check.new('Ruby', Gem::Version.new(RUBY_VERSION) >= Gem::Version.new(RUBY), "#{RUBY_VERSION} (needs #{RUBY} or newer)")
    end

    def gems
      missing = GEMS.reject { |name| Gem::Specification.any? { |spec| spec.name == name } }
      Check.new('gems', missing.empty?, missing.empty? ? GEMS.join(', ') : "missing #{missing.join(', ')}: run bundle install")
    end

    # Present, and at the commit this checkout names.
    def submodule(path)
      dir = File.join(@root, path)
      return Check.new(path, false, 'missing: run git submodule update --init') if !Dir.exist?(dir) || Dir.empty?(dir)
      return Check.new(path, nil, 'present; not a git checkout, so its version is not known') unless File.exist?(File.join(dir, '.git'))
      here, = run('git', '-C', dir, 'rev-parse', 'HEAD')
      pin, = run('git', '-C', @root, 'rev-parse', "HEAD:#{path}")
      return Check.new(path, true, here[0, 12]) if here == pin
      Check.new(path, false, "at #{here[0, 12]}, this checkout needs #{pin[0, 12]}: run git submodule update --init")
    end

    def vulkan
      Dir.mktmpdir do |dir|
        source = File.join(dir, 'probe.c')
        File.write(source, "#include <vulkan/vulkan.h>\nint main(void) { return !vkGetInstanceProcAddr(0, \"vkCreateInstance\"); }\n")
        _, error, ok = run(ENV.fetch('CC', 'cc'), source, '-o', File.join(dir, 'probe'), '-lvulkan')
        Check.new('Vulkan headers and loader', ok, ok ? 'found' : "cannot build with them: #{first(error)}")
      end
    end

    def glslc
      version, _, found = run('glslc', '--version')
      return Check.new('glslc', false, 'not found: install shaderc (or the LunarG Vulkan SDK)') unless found
      version = version.lines.first.to_s.strip
      Dir.mktmpdir do |dir|
        source = File.join(dir, 'probe.comp')
        File.write(source, PROBE)
        _, error, ok = run('glslc', '--target-env=vulkan1.3', source, '-o', File.join(dir, 'probe.spv'))
        next Check.new('glslc', true, version) if ok
        Check.new('glslc', false, "#{version} does not know GL_EXT_integer_dot_product, which 12 shaders need. Use a newer shaderc, " \
                                  "such as the LunarG Vulkan SDK's (#{first(error).sub(/\A.*?error: /, '')})")
      end
    end

    private

    # Its output, its errors and whether it succeeded; never raises.
    def run(*command)
      out, error, status = Open3.capture3(@env, *command)
      [out.strip, error, status.success?]
    rescue SystemCallError => e
      ['', e.message, false]
    end

    def first(text) = text.lines.map(&:strip).find { |line| line.include?('error') } || text.lines.first.to_s.strip
  end
end
