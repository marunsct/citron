require 'etc'
require 'rbconfig'
require_relative 'lib/citron/build'

JOBS = ENV.fetch('JOBS', [Etc.nprocessors, 8].min).to_s
NATIVE_BUILD = 'build/citron-native'
LLAMA_SRC = 'deps/llama.cpp'
LLAMA_BUILD = File.expand_path(ENV.fetch('LLAMA_BUILD', 'build/llama-vulkan'))

task :submodule do
  abort 'Initialize llama.cpp with git submodule update --init' unless File.file?("#{LLAMA_SRC}/CMakeLists.txt")
end

def build_native(sanitize: false)
  options = ["-DCITRON_SANITIZE=#{sanitize ? 'ON' : 'OFF'}", "-DCITRON_WERROR=#{ENV['WERROR'] == '1' ? 'ON' : 'OFF'}"]
  %w[RUBY_HEADER_DIR RUBY_ARCH_HEADER_DIR].each do |key|
    options << "-D#{key}=#{ENV.fetch(key)}" if ENV.key?(key)
  end
  sh 'cmake', '-S', 'ext/citron', '-B', NATIVE_BUILD, '-DCMAKE_BUILD_TYPE=Release',
     "-DRUBY_HEADER_HINT=#{RbConfig::CONFIG.fetch('rubyhdrdir')}",
     "-DRUBY_ARCH_HEADER_HINT=#{RbConfig::CONFIG.fetch('rubyarchhdrdir')}",
     "-DRUBY_DLEXT=#{RbConfig::CONFIG.fetch('DLEXT')}", *options
  sh 'cmake', '--build', NATIVE_BUILD, '--parallel', JOBS, '--target', 'citron_native'
end

desc 'Build the Ruby extension with statically linked llama.cpp and ggml (WERROR=1: no warnings in the C files)'
task native: :submodule do
  build_native
  Citron::Build.record(commit: Citron::Build.commit)
end

desc 'Compile Vulkan shaders and quantization tables'
task shaders: :submodule do
  sh 'make', '-f', 'ext/citron/shaders.mk', '-j', JOBS, 'all'
  Citron::Build.record(glslc: IO.popen(%w[glslc --version], &:gets).to_s.strip)
end

desc 'Prepare the bundled llama.cpp chat UI for citron --listen'
task chat_ui: :submodule do
  src = File.expand_path(LLAMA_SRC)
  dest = File.expand_path('build/citron-ui')
  mkdir_p dest
  Dir.chdir(src) do
    sh 'cmake', "-DLLAMA_SOURCE_DIR=#{src}", "-DUI_SOURCE_DIR=#{src}/ui/apps/chat",
       "-DUI_BINARY_DIR=#{dest}", '-DHF_BUCKET=ggml-org/llama-ui', '-DHF_ENABLED=ON',
       '-P', "#{src}/scripts/ui-assets.cmake"
  end
  abort 'Chat UI unavailable. Build ui/apps/chat/dist in deps/llama.cpp or retry rake chat_ui.' unless
    [dest, "#{src}/ui/apps/chat"].any? { |dir| File.file?("#{dir}/dist/index.html") }
end

desc 'Build Citron'
task compile: [:native, :shaders]
task default: [:compile, :chat_ui]

desc 'Compile the extra shaders for diagnostics and experimental benchmark modes'
task diagnostics: :native do
  sh 'make', '-f', 'diagnostics/shaders.mk', '-j', JOBS, 'diagnostics'
end

desc 'Build the optional HIP compute-unit diagnostic'
task :hip do
  sh 'make', '-f', 'diagnostics/shaders.mk', 'build/bench-cu-split'
end

desc 'Build the optional llama.cpp Vulkan comparison tools (LLAMA_BUILD can select an existing build)'
task reference: :submodule do
  unless ENV.key?('LLAMA_BUILD')
    sh 'cmake', '-S', LLAMA_SRC, '-B', LLAMA_BUILD, '-DCMAKE_BUILD_TYPE=Release',
       '-DBUILD_SHARED_LIBS=ON', '-DGGML_VULKAN=ON', '-DLLAMA_BUILD_TESTS=OFF',
       '-DLLAMA_BUILD_EXAMPLES=ON', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_BUILD_APP=OFF'
    sh 'cmake', '--build', LLAMA_BUILD, '--parallel', JOBS, '--target', 'llama-debug', 'llama-completion', 'llama-server'
  end
  mkdir_p 'build'
  libdir = File.join(LLAMA_BUILD, 'bin')
  cxx = [ENV.fetch('CXX', 'c++'), '-O2', "-I#{LLAMA_SRC}/include", "-I#{LLAMA_SRC}/ggml/include"]
  libs = ["-L#{libdir}", "-Wl,-rpath,#{libdir}"]
  sh(*cxx, 'diagnostics/reference-logits.cpp', '-o', 'build/reference-logits', *libs, '-lllama', '-lggml', '-lggml-base')
  sh(*cxx, 'diagnostics/bench-matvec.cpp', '-o', 'build/bench-matvec', *libs, '-lggml-vulkan', '-lggml-base')
end

desc 'Write docs/options.md from the table in lib/citron/options.rb'
task :docs do
  require_relative 'lib/citron/options'
  File.write('docs/options.md', Citron::Options.markdown)
end

desc 'Run the Ruby tests'
task test: :native do
  # Some read this repository's files, which are UTF-8, as text.
  ENV['LANG'] ||= 'C.UTF-8'
  Dir['test/*_test.rb'].sort.each { |file| ruby file }
end

desc 'Serve the dashboard over made-up GPUs and traffic, to work on it anywhere (PORT=18080, SCENARIO=healthy)'
task :dashboard_demo do
  ruby 'test/support/run_dashboard_demo.rb'
end

desc 'Write build/dashboard-preview.html: the dashboard with made-up data in one file, for people without a server'
task :dashboard_preview do
  ruby 'test/support/dashboard_preview.rb'
end

desc 'Run the tests of the C extension with ASan and UBSan, then build it as usual again'
task sanitize: :submodule do
  build_native(sanitize: true)
  libraries = %w[libasan.so libubsan.so].map { |name| IO.popen([ENV.fetch('CC', 'cc'), "-print-file-name=#{name}"], &:read).strip }
  # Ruby's threads unmap the alternate signal stacks themselves; what it
  # keeps until the process ends is no leak of ours.
  environment = {'LD_PRELOAD' => libraries.join(' '), 'ASAN_OPTIONS' => 'detect_leaks=0:use_sigaltstack=0'}
  %w[native vocab gguf devices].each { |name| sh environment, RbConfig.ruby, "test/#{name}_test.rb" }
ensure
  build_native
end

desc 'Check that the tools and libraries the build needs are here and able'
task :doctor do
  require_relative 'ext/citron/doctor'
  checks = Citron::Doctor.new(__dir__).checks
  checks.each { |check| puts format('%-5s %s: %s', {true => 'ok', false => 'FAIL', nil => 'note'}[check.ok], check.name, check.message) }
  exit 1 if checks.any? { |check| check.ok == false }
end

desc 'Print the checks that need a GPU (docs/gpu-checks.md); RUN=1 runs them, ONLY=TEXT those whose title has it'
task :gpu_checks do
  require_relative 'ext/citron/gpu_checks'
  Citron::GpuChecks.new(File.read(File.join(__dir__, 'docs/gpu-checks.md')), only: ENV['ONLY']).report(run: ENV['RUN'] == '1') or exit 1
end
