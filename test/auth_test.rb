require 'minitest/autorun'
require 'tmpdir'
require_relative 'support/server_rig'
require_relative '../lib/citron/options'

# Who may use the server: --api-key and --check-host.
class AuthTest < Minitest::Test
  # Everything a server answers, but /health.
  PATHS = %w[/v1/models /v1/chat/completions /v1/completions /v1/chat/completions/control /v1/messages /v1/messages/count_tokens /v1/responses
             /v1/cache/release /props /slots /metrics /stats /stats/now /stats/window /stats/timeline /stats/requests /stats/requests/x /stats/misses/text /dashboard /tools /tokenize /detokenize
             /apply-template /api/hello /admin /admin/gpus /admin/gpus/1/drain /admin/../props / /index.html /v1/nothing /health/ /health/../props //props /healthy].freeze

  def basic(password, user = 'me') = {'Authorization' => "Basic #{["#{user}:#{password}"].pack('m0')}"}

  def test_every_path_needs_the_key
    ServerRig.open(api_key: 's3cret:k') do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      PATHS.each do |path|
        [rig.get(path), rig.post(path, {}), rig.post(path, {}, 'Authorization' => 'Bearer nope')].each do |response|
          assert_equal 401, response.code, path
          assert_match(/\ABasic realm=/, response['www-authenticate'])
        end
      end
      assert_equal 200, rig.get('/health').code
      ['s3cret', 's3cret:k2', '', 'S3cret:k'].each { |key| assert_equal 401, rig.get('/props', 'x-api-key' => key).code, key }
      [{'Authorization' => 'Bearer s3cret:k'}, {'Authorization' => 'bearer  s3cret:k '}, {'x-api-key' => 's3cret:k'}, basic('s3cret:k'), basic('s3cret:k', ''),
       # Claude Code may send a login of its own beside the key.
       {'Authorization' => 'Bearer login', 'x-api-key' => 's3cret:k'}].each do |headers|
        assert_equal 200, rig.get('/props', headers).code, headers.inspect
        assert_equal 200, rig.chat(headers: headers).code, headers.inspect
      end
      ['Basic', 'Basic !!!', 'Bearer', 'Digest s3cret:k', 's3cret:k', "Basic #{['s3cret:k'].pack('m0')}"].each do |value|
        assert_equal 401, rig.get('/props', 'Authorization' => value).code, value
      end
      refusals = rig.get('/metrics', 'x-api-key' => 's3cret:k').body[/citron_refusals_total\{reason="unauthorized"\} (\d+)/, 1].to_i
      assert_equal PATHS.size*3+4+6, refusals
      refute_match(/s3cret/, rig.log)
      refute_match(/s3cret/, rig.get('/props', basic('s3cret:k')).body)
    end
  end

  # Without a token of its own, /admin needs the key and this machine.
  def test_admin_needs_the_key_as_well
    ServerRig.open(api_key: 'k') do |rig|
      key = {'x-api-key' => 'k'}
      refused = rig.get('/admin/gpus')
      assert_equal [401, 'A valid API key is needed'], [refused.code, refused.error['message']]
      assert_equal [200, 200], [rig.get('/admin/gpus', key).code, rig.get('/admin/gpus', basic('k')).code]
      [{'Host' => 'evil.example'}, {'X-Forwarded-For' => '10.0.0.7'}].each { |from| assert_equal 403, rig.get('/admin/gpus', key.merge(from)).code }
      assert_includes rig.get('/metrics', key).body, %(citron_refusals_total{reason="unauthorized"} 3\n)
    end
  end

  # With one, that opens /admin and nothing else, and the key all but /admin.
  def test_the_admin_token_beside_the_key
    ServerRig.open(api_key: 'k', admin_token: 't', check_host: true) do |rig|
      bearer = ->(text) { {'Authorization' => "Bearer #{text}"} }
      assert_equal 200, rig.get('/admin/gpus', bearer.('t')).code
      assert_equal 409, rig.post('/admin/gpus/default/drain', '', bearer.('t')).code
      [{}, bearer.('k'), basic('k'), {'x-api-key' => 'k'}, {'x-api-key' => 't'}].each do |headers|
        refused = rig.get('/admin/gpus', headers)
        assert_equal [401, 'Bearer'], [refused.code, refused['www-authenticate']], headers
      end
      %w[/props /admin /admin/../props /administrator /v1/cache/release].each { |path| assert_equal 401, rig.get(path, bearer.('t')).code, path }
      assert_equal 200, rig.get('/props', bearer.('k')).code
      assert_equal 421, rig.get('/admin/gpus', bearer.('t').merge('Host' => 'evil.example')).code
      refute_match(/"t"|"k"/, rig.get('/props', bearer.('k')).body)
    end
  end

  def test_the_refusal_is_in_the_words_of_each_api
    ServerRig.open(api_key: 'k') do |rig|
      assert_equal({'type' => 'error', 'error' => {'type' => 'authentication_error', 'message' => 'A valid API key is needed'}}, rig.post('/v1/messages', {}).json)
      assert_equal %w[invalid_request_error unauthorized], rig.post('/v1/responses', {}).error.values_at('type', 'code')
      assert_equal 'unauthorized', rig.chat.error['code']
    end
  end

  def test_without_a_key_any_is_accepted
    ServerRig.open do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      assert_equal [200, 200], [rig.chat.code, rig.chat(headers: {'Authorization' => 'Bearer whatever'}).code]
    end
  end

  def test_the_files_of_the_chat_ui_need_it_too
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, 'index.html'), 'chat')
      Citron::Server.stub(:ui_dir, dir) do
        ServerRig.open(api_key: 'k') do |rig|
          assert_equal [401, 401, 200], [rig.get('/').code, rig.get('/index.html').code, rig.get('/', basic('k')).code]
        end
      end
    end
  end

  def test_a_key_in_a_file
    Dir.mktmpdir do |dir|
      file = File.join(dir, 'key')
      File.write(file, "  k1\n")
      assert_equal 'k1', Citron::Server::Auth.key(nil, file)
      File.write(file, "\n")
      [[nil, file], ['k', file], [nil, File.join(dir, 'none')]].each { |given| assert_raises(ArgumentError) { Citron::Server::Auth.key(*given) } }
    end
  end

  def test_the_settings_do_not_show_the_key
    config = Citron::Options.resolve(%w[--listen --model m --api-key s3cret])
    refute_match(/s3cret/, [config.table, config.to_h, config.sources].inspect)
    assert_equal true, config.to_h['api-key']
    assert_equal 's3cret', config.server_arguments[1][:api_key]
  end

  def test_names_may_be_given_again
    config = Citron::Options.resolve(%w[--listen --model m --model-alias a,b --model-alias c --allow-host x.y])
    assert_equal [%w[a b c], %w[x.y]], config.server_arguments[1].values_at(:model_alias, :allow_host)
    assert_raises(OptionParser::InvalidArgument) { Citron::Options.resolve(%w[--model-alias a,,b]) }
  end

  def test_other_names_of_the_model
    ServerRig.open(model_alias: %w[claude-haiku-5-5]) do |rig|
      rig.engine.reply = rig.tokens('Hello.')
      assert_equal %w[rig claude-haiku-5-5], rig.get('/v1/models').json['data'].map { |model| model['id'] }
      assert_equal 'claude-haiku-5-5', rig.get('/v1/models/claude-haiku-5-5').json['id']
      assert_equal 404, rig.get('/v1/models/other').code
      assert_equal [200, 'rig'], rig.chat(model: 'claude-haiku-5-5').then { |r| [r.code, r.json['model']] }
      assert_equal 404, rig.chat(model: 'claude-haiku').code
    end
  end

  def test_foreign_host_names_are_served_logged_once_and_counted
    ServerRig.open(allow_host: ['Citron.Home']) do |rig|
      ['localhost', "127.0.0.1:#{rig.port}", '[::1]:80', 'LOCALHOST:1', 'citron.home', 'citron.home.:80'].each { |host| assert_equal 200, rig.get('/props', 'Host' => host).code }
      assert_includes rig.get('/metrics').body, "citron_foreign_host_requests_total 0\n"
      3.times { assert_equal 200, rig.get('/props', 'Host' => 'evil.example:8080').code }
      rig.get('/props', 'Host' => '127.0.0.1.evil.example')
      assert_includes rig.get('/metrics').body, "citron_foreign_host_requests_total 4\n"
      assert_equal 1, rig.log.scan('host name "evil.example"').size
    end
  end

  def test_check_host_refuses_them
    ServerRig.open(check_host: true) do |rig|
      refused = rig.get('/stats/requests', 'Host' => 'evil.example:8080')
      assert_equal [421, 'host_not_allowed'], [refused.code, refused.error['code']]
      assert_equal [200, 200], [rig.get('/health', 'Host' => 'evil.example').code, rig.get('/props').code]
    end
  end

  def test_the_address_that_a_request_came_to_is_ours
    ServerRig.open(check_host: true, host: '0.0.0.0') do |rig|
      app = rig.app
      came_to = ->(host, address) { Struct.new(:host, :addr) { def [](_) = host }.new(host, ['AF_INET', 1, 'x', address]) }
      assert_nil app.send(:foreign_host, came_to.call('192.168.1.5:2001', '192.168.1.5'))
      assert_nil app.send(:foreign_host, came_to.call('[fe80::1]:2001', 'fe80::1%eth0'))
      assert_nil app.send(:foreign_host, came_to.call('192.168.1.5', '::ffff:192.168.1.5'))
      assert_equal '192.168.1.6', app.send(:foreign_host, came_to.call('192.168.1.6', '192.168.1.5'))
    end
  end

  def test_an_open_server_is_warned_about
    ServerRig.open(host: '0.0.0.0') { |rig| assert_match(/anyone who can reach 0\.0\.0\.0 may use this server/, rig.log) }
    ServerRig.open(host: '0.0.0.0', api_key: 'k') { |rig| refute_match(/anyone/, rig.log) }
    ServerRig.open { |rig| refute_match(/anyone/, rig.log) }
  end

  def test_chat_completions_get_a_keepalive_only_if_asked
    [[nil, 0], [0.3, 1]].each do |seconds, least|
      ServerRig.open(sse_keepalive: seconds) do |rig|
        rig.engine.reply = rig.tokens('Hello.')
        rig.engine.prefill_delay = 1
        count = rig.chat(stream: true).body.scan(/^: keep-alive\n\n/).size
        least.zero? ? assert_equal(0, count) : assert_operator(count, :>=, least)
      end
    end
  end
end
