'use strict';
// Checks of the dashboard's page, run by test/dashboard_page_test.rb:
//   node page_checks.js BASE NAME...
const assert = require('node:assert/strict');
const {Page} = require('./page_dom.js');

const base = process.argv[2];
const BROKEN = /undefined|NaN|\[object|null|Infinity/;
const visible = (page) => page.document.querySelector('body').childNodes.filter(n => n.tagName !== 'script').map(n => n.textContent).join('\n');
const ask = (key, body = {}) => fetch(base + '/v1/chat/completions', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: key, max_tokens: 3, ...body})});
const charts = (page) => page.$('charts').children;
const last = (page) => page.requests.at(-1).path;

const checks = {
  async 'every part is there'() {
    const page = await Page.open(base);
    await page.pass(2);
    assert.equal(page.text('word'), 'Healthy');
    assert.match(page.text('sentence'), /^2 of 8 slots in use, nothing waits\./);
    assert.match(page.document.title, /^Healthy \| Citron$/);
    assert.equal(page.$('answers').children.length, 4);
    for (const answer of page.$('answers').children) assert.match(answer.textContent, /\?.+\w/);
    assert.equal(page.$('gpus').children.length, 2);
    assert.equal(page.$('gpus').querySelectorAll('tbody').reduce((n, body) => n + body.children.length, 0), 8);
    assert.match(page.text('gpus'), /prefill 60%/);
    for (const id of ['percentiles', 'cards', 'misses', 'rows', 'groups', 'sensors', 'memory']) assert.ok(page.table(id).length > 1, id);
    for (const id of ['share', 'cache-sub', 'requests-sub', 'conversations-sub', 'sensors-note', 'advice-list', 'time-sub', 'links', 'time-legend']) assert.ok(page.text(id), id);
    assert.match(page.text('sensors'), /x4 of x16/);
    assert.doesNotMatch(visible(page), BROKEN);
    // Every column has a head, and on a phone every cell a name.
    for (const table of page.document.querySelectorAll('table')) {
      const heads = table.querySelectorAll('th').filter(th => th.getAttribute('scope') === 'col').length;
      if (!heads) continue;
      for (const row of table.querySelector('tbody').children) {
        const cells = row.children;
        assert.equal(cells.reduce((n, c) => n + Number(c.getAttribute('colspan') || 1), 0), heads, row.textContent);
        if (cells.length === heads && table.className === 'stack') for (const cell of cells) assert.ok(cell.getAttribute('data-label'), row.textContent);
      }
    }
  },

  async 'no chart is empty, whatever the window'() {
    for (const minutes of [15, 60, 360, 1440]) {
      const page = await Page.open(base, '?minutes=' + minutes);
      assert.equal(charts(page).length, 5);
      for (const chart of charts(page)) {
        const name = `${chart.querySelector('h3').textContent}, ${minutes} minutes`, plot = chart.querySelector('svg');
        for (const path of plot.querySelectorAll('path')) assert.match(path.getAttribute('d'), /^M[\d.]+,[\d.]+L/, name);
        assert.doesNotMatch(plot.querySelectorAll('path').map(p => p.getAttribute('d')).join(), /NaN|-\d/, name);
        const ticks = plot.querySelectorAll('text').map(t => t.textContent).filter(t => /^[\d.,]+[KM%]?$/.test(t));
        assert.ok(ticks.length >= 2 && new Set(ticks).size === ticks.length, `${name}: ${ticks}`);
      }
      await page.press(charts(page)[2].querySelector('button'));
      assert.equal(charts(page)[2].querySelector('tbody').children.length, 60);
      assert.equal(charts(page)[2].querySelector('tbody').children[0].children.length, 3);
    }
  },

  async 'ticks of counted things are whole'() {
    const {wholeTicks, nice} = (await Page.open(base)).global.citronPage;
    assert.deepEqual(wholeTicks(1), [0, 1]);
    assert.deepEqual(wholeTicks(4), [0, 1, 2, 3, 4]);
    for (const max of [2, 3, 5, 7, 8, 12, 18, 24]) { const t = wholeTicks(max); assert.equal(t.at(-1), max); assert.ok(t.length >= 3 && t.length <= 6 && t.every(Number.isInteger), `${max}: ${t}`); }
    for (const max of [1, 2, 3, 5, 9, 40]) assert.ok(Number.isInteger(nice(max, true)), String(max));
  },

  async 'the first line says how the server is'() {
    const {status} = (await Page.open(base)).global.citronPage;
    const now = (changes = {}, ...gpus) => ({health: 'ok', queue: {waiting: 0, depth: 8}, live: [], last_hour: {seconds: 3600, refused: 0}, last_minute: {all_full_share: 0},
      gpus: [{label: 'GPU 1', state: 'ready', slots: 4, busy: 2, ...gpus[0]}, {label: 'GPU 2', state: 'ready', slots: 4, busy: 1, ...gpus[1]}], ...changes});
    const says = (d) => status(d).join(' | ');
    assert.equal(says(now()), 'Healthy | good | 3 of 8 slots in use, nothing waits. Nothing refused in the last hour.');
    assert.equal(says(now({last_hour: {seconds: 120, refused: 1}})), 'Healthy | good | 3 of 8 slots in use, nothing waits. 1 request refused in the last 2 min.');
    const full = [{busy: 4}, {busy: 4}];
    assert.equal(says(now({queue: {waiting: 2, oldest_ms: 2100}}, ...full)), 'Full | warn | 8 of 8 slots in use, 2 waiting (the first for 2.1 s).');
    // All taken for a moment is no news; for most of a minute it is.
    assert.match(says(now({}, ...full)), /^Healthy/);
    assert.match(says(now({last_minute: {all_full_share: 0.7}}, ...full)), /^Full .*the next request waits/);
    assert.match(says(now({queue: {waiting: 1}})), /^Full .*need a larger slot/);
    assert.equal(says(now({queue: {waiting: 1, reserved: 1}}, {busy: 4}, {busy: 3})), 'Full | warn | 7 of 8 slots in use, 1 waiting. The free one is kept for requests of high priority.');
    assert.match(says(now({queue: {waiting: 1, reserved: 1}}, {busy: 4}, {busy: 2})), /need a larger slot/);
    const failed = {state: 'failed', busy: 0, error: 'GPU memory is full'};
    assert.equal(says(now({health: 'degraded'}, {}, failed)), 'Degraded | warn | GPU 2 failed: GPU memory is full. GPU 1 serves: 2 of 4 slots in use, nothing waits.');
    assert.match(says(now({health: 'degraded'}, {}, {state: 'draining', busy: 1})), /GPU 2 is being drained \(1 request left\)\. GPU 1 serves: 2 of 4/);
    assert.equal(says(now({health: 'loading'}, {}, {state: 'loading', busy: 0})), 'Loading | warn | GPU 2 loads the model. GPU 1 serves: 2 of 4 slots in use, nothing waits.');
    assert.equal(says(now({health: 'loading'}, {state: 'loading', busy: 0}, {state: 'loading', busy: 0})), 'Loading | warn | GPU 1 and GPU 2 load the model. Requests wait until it is ready.');
    assert.match(says(now({health: 'failed'}, failed, failed)), /^Down \| bad \| No GPU serves/);
    assert.match(says(now({health: 'drained'}, {state: 'drained'}, {state: 'drained'})), /^Out of service \| bad/);
    assert.equal(says(now({health: 'stopping'})), 'Stopping | warn | The server is shutting down. It lets 3 requests finish first; new requests are refused.');
  },

  async 'why a request was slow'() {
    const {why} = (await Page.open(base)).global.citronPage;
    const r = {v: 2, status: 'ok', duration_ms: 18240, parse_ms: 38, queue_ms: 16, move_ms: 0, gpu_wait_ms: 940, setup_ms: 310, prefill_ms: 782, prefill_own_ms: 610, decode_ms: 16141, decode_own_ms: 11290, tail_ms: 12,
      blocked_setup_ms: 55, blocked_prefill_ms: 4720, blocked_decode_ms: 240, stall_n: 1, stalled_ms: 1810, prompt_tokens: 37600, cached_tokens: 36500, prefill_tokens: 1100, generated_tokens: 1500, decode_per_second: 93};
    assert.equal(why(r).join(' '), 'Took 18.2 s, of which 6.0 s (33%) was waiting, mostly while the GPU read the prompts of others. The reply stood still once, for 1.8 s in all. The cache served 97% of its prompt.');
    assert.match(why({...r, queue_ms: 9000, duration_ms: 27000})[0], /mostly for a free slot\.$/);
    assert.match(why({...r, queue_ms: 9000, lost_ms: 8900, duration_ms: 27000, requeued: 'gpu_failure'}).join(' '), /lost when its GPU failed.*ran again/);
    assert.match(why({...r, decode_own_ms: 16141, prefill_own_ms: 782, gpu_wait_ms: 10})[0], /almost none of it waiting\. Most went to writing 1,500 tokens at 93 a second/);
    assert.match(why({...r, cache_cause: 'reply_resent_differently', cache_lost_tokens: 12000, cache_part: {role: 'assistant', index: 37, of: 52, tool: 'edit'}}).join(' '),
      /could have served 12\.0K more tokens, but an earlier reply came back in another form than it was sent \(call of edit, message 37 of 52\)/);
    assert.deepEqual(why({status: 'refused', refusal: 'queue_full', http: 503}), ['Refused (HTTP 503): every slot was in use and the queue was full.']);
    assert.match(why({status: 'ok', duration_ms: 500, prefill_ms: 5})[0], /older server/);
    assert.match(why({...r, finish_reason: 'length'}).at(-1), /its token limit/);
    assert.match(why({...r, finish_reason: 'length', deadline: true}).at(-1), /time limit/);
    assert.match(why({...r, status: 'cancelled'})[0], /^The client went away after 18\.2 s/);
  },

  async 'a request opens, and its address leads back to it'() {
    const page = await Page.open(base), body = page.$('rows');
    const button = body.children[0].querySelector('button');
    assert.equal(button.getAttribute('aria-expanded'), 'false');
    await page.press(button);
    const detail = body.children[1].textContent;
    for (const part of [/Took|went away|Failed/, /Decode/, /Prompt/, /whole record/]) assert.match(detail, part);
    assert.doesNotMatch(detail, BROKEN);
    const id = /open=([\w-]+)/.exec(page.address)[1], open = body.children[1];
    await page.pass(25);
    assert.equal(body.children.indexOf(open), 1, 'the open row is not made anew');
    const other = await Page.open(base, page.address);
    assert.match(other.text('rows'), /whole record/);
    // One that the list does not have.
    const old = (await (await fetch(base + '/stats/requests?limit=2000')).json())[0].id;
    const third = await Page.open(base, '?minutes=15&open=' + old);
    assert.ok(third.text('rows').includes(old));
    await page.press(body.children[0].querySelector('button'));
    assert.doesNotMatch(page.address, new RegExp(id));
  },

  async 'refused requests and those of older servers show'() {
    const page = await Page.open(base, '?minutes=1440&status=refused');
    const rows = page.table('rows');
    assert.ok(rows.length > 0 && rows.every(r => /^refused: /.test(r[1])), rows[0]?.join());
    assert.equal(page.$('f-status').value, 'refused');
    await page.press(page.$('rows').children[0].querySelector('button'));
    assert.match(page.text('rows'), /every slot was in use and the queue was full/);
    const old = await Page.open(base, '?key=an-older-server');
    assert.equal(old.table('rows').length, 1);
    assert.match(old.table('rows')[0].join(' '), /finished GPU 1 .* diverged/);
    await old.press(old.$('rows').children[0].querySelector('button'));
    assert.match(old.text('rows'), /older server wrote this record/);
    assert.doesNotMatch(visible(old), BROKEN);
  },

  async 'filters ask the server and live in the address'() {
    const page = await Page.open(base, '?minutes=360');
    page.$('f-status').value = 'length';
    page.$('f-status').fire('change');
    await page.settle();
    assert.match(last(page), /status=length/);
    assert.ok(page.table('rows').every(r => r[1] === 'cut off'));
    page.$('f-slow').checked = true;
    page.$('f-slow').fire('change');
    await page.settle();
    assert.match(last(page), /min_ms=\d/);
    assert.match(page.address, /minutes=360&status=length&slow=1/);
    await page.press('Clear filters');
    assert.equal(page.address, '?minutes=360');
    // From a row about misses to its requests.
    await page.press(page.$('misses').children[0].querySelector('button'));
    assert.match(last(page), /cause=/);
    assert.equal(page.document.scrolled, page.$('requests'));
    page.$('f-key').value = 'nobody has this';
    page.$('f-key').fire('input');
    await page.pass(1);
    assert.match(page.text('rows'), /No request in this window matches/);
    await page.press(page.$('windows').querySelectorAll('button')[0]);
    assert.match(page.address, /minutes=15/);
    assert.ok(page.requests.some(r => r.path === '/stats/window?minutes=15'));
  },

  async 'what clients send stays text'() {
    const label = '<img src=x onerror=alert(1)>"&amp;';
    assert.equal((await ask('evil', {user: label})).status, 200);
    const page = await Page.open(base, '?by=labels');
    assert.ok(page.table('rows')[0].some(cell => cell.includes(label)));
    await page.press(page.$('rows').children[0].querySelector('button'));
    assert.ok(page.$('rows').children[1].textContent.includes(label));
    assert.equal(page.document.querySelectorAll('img').length, 0);
    assert.doesNotMatch(page.html.match(/<script>[\s\S]*<\/script>/g).join(), /innerHTML|insertAdjacentHTML|document\.write|\beval\b/);
  },

  async 'new rows come in without touching the others'() {
    const page = await Page.open(base), body = page.$('rows');
    await page.pass(1);
    const first = body.children[0], button = first.querySelector('button'), slots = page.$('gpus').querySelectorAll('tr'), advice = page.$('advice-list').children;
    button.focus();
    const asked = page.requests.length;
    await page.pass(3);
    assert.equal(page.requests.slice(asked).filter(r => r.path.startsWith('/stats/requests')).length, 0, 'nothing ended, so nothing is asked for');
    assert.equal((await ask('fresh', {user: 'fresh'})).status, 200);
    await page.pass(3);
    assert.match(body.children[0].textContent, /fresh/);
    assert.equal(body.children[1], first);
    assert.equal(page.document.activeElement, button);
    assert.match(page.requests.slice(asked).find(r => r.path.startsWith('/stats/requests')).path, /after=/);
    assert.ok(page.$('gpus').querySelectorAll('tr').every((row, i) => row === slots[i]));
    await page.pass(11);
    assert.ok(page.$('advice-list').children.every((item, i) => item === advice[i]));
  },

  async 'how often it asks'() {
    const page = await Page.open(base), count = (from) => { const paths = page.requests.slice(from).map(r => r.path.split('?')[0]); return (name) => paths.filter(p => p === name).length; };
    await page.pass(11);
    let from = page.requests.length;
    await page.pass(60);
    let n = count(from);
    assert.ok(n('/stats/now') >= 55 && n('/stats/now') <= 61, String(n('/stats/now')));
    assert.ok(n('/stats/window') <= 6 && n('/stats/timeline') <= 6 && n('/stats/window') >= 4);
    page.document.hidden = true;
    await page.pass(2);
    from = page.requests.length;
    await page.pass(120);
    n = count(from);
    assert.ok(n('/stats/now') <= 4 && n('/stats/window') === 0 && page.requests.length - from <= 4, String(page.requests.length - from));
    page.document.hidden = false;
    for (const f of page.document.listeners.visibilitychange) f();
    await page.settle();
    await page.press('Pause updates');
    from = page.requests.length;
    await page.pass(60);
    assert.equal(page.requests.length, from);
    assert.match(page.text('sentence'), /Updates are paused/);
    await page.press('Resume updates');
    await page.pass(5);
    assert.ok(page.requests.length - from < 12, 'one timer, not two');
    assert.match(page.text('sentence'), /slots in use/);
  },

  async 'a server that does not answer'() {
    const page = await Page.open(base);
    page.down = true;
    await page.pass(4);
    assert.equal(page.text('word'), 'No answer');
    assert.match(page.text('sentence'), /cannot be reached\. Everything below is as of/);
    assert.ok(page.table('rows').length > 1);
    page.down = false;
    await page.pass(12);
    assert.equal(page.text('word'), 'Healthy');
  },

  async 'keyboard and screen reader'() {
    const page = await Page.open(base);
    const plot = charts(page)[2].querySelector('svg');
    assert.equal(plot.getAttribute('tabindex'), '0');
    plot.focus();
    for (const key of ['ArrowLeft', 'ArrowLeft', 'Home', 'ArrowRight', 'End']) assert.ok(plot.fire('keydown', {key}).prevented);
    await page.pass(1.1);
    assert.match(page.text('say'), /to now: Slots in use [\d.]+, Waiting [\d.]+/);
    assert.equal(page.$('tip').hidden, false);
    // The next answer draws the chart again; the reader stays where they were.
    await page.pass(11);
    assert.equal(page.document.activeElement, charts(page)[2].querySelector('svg'));
    plot.fire('keydown', {key: 'Escape'});
    const line = page.$('timeline').querySelector('svg');
    line.focus();
    for (const key of ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft']) line.fire('keydown', {key});
    await page.pass(1.1);
    assert.match(page.text('say'), /^GPU [12] slot \d: .*(Decode|Prefill)/);
    const at = page.text('say').split(',')[0];
    await page.pass(11);
    assert.equal(page.document.activeElement, page.$('timeline').querySelector('svg'));
    assert.equal(page.text('say').split(',')[0], at, 'still at the same request');
    page.document.activeElement.fire('keydown', {key: 'Enter'});
    await page.settle();
    assert.match(page.address, /open=/);
    await page.press('Table', page.$('time'));
    assert.ok(page.$('timeline').querySelector('tbody').children.length > 5);
    // Said when the word changes, not with every number.
    const said = page.text('announce');
    await page.pass(5);
    assert.equal(page.text('announce'), said);
    for (const node of page.document.querySelectorAll('button')) assert.ok(node.textContent.trim() || node.getAttribute('aria-label'));
  },

  async 'a theme is kept'() {
    const page = await Page.open(base);
    await page.press('Dark');
    assert.equal(page.document.documentElement.getAttribute('data-theme'), 'dark');
    assert.equal(page.storage['citron-theme'], 'dark');
    await page.press('Auto');
    assert.equal(page.document.documentElement.getAttribute('data-theme'), null);
  },

  async 'draining a GPU, and the last one'() {
    const page = await Page.open(base), buttons = () => page.$('gpus').querySelectorAll('button'), posts = () => page.requests.filter(r => r.method === 'POST');
    assert.equal(buttons()[1].textContent, 'Drain');
    assert.equal(buttons()[1].getAttribute('aria-label'), 'Drain GPU 2');
    await page.press(buttons()[1]);
    assert.ok(page.$('ask').open);
    assert.match(page.text('ask-text'), /GPU 1 goes on serving/);
    assert.ok(page.$('ask-token-label').hidden);
    await page.press('Cancel');
    assert.equal(posts().length, 0);
    await page.press(buttons()[1]);
    await page.press(page.$('ask-yes'));
    assert.equal(posts()[0].path, '/admin/gpus/2/drain');
    assert.equal(posts()[0].headers['Content-Type'], 'application/json');
    assert.equal(page.$('ask').open, false);
    await page.pass(3);
    assert.equal(page.text('word'), 'Degraded');
    assert.equal(buttons()[1].textContent, 'Resume');
    await page.press(buttons()[0]);
    assert.match(page.text('ask-text'), /No other GPU is ready/);
    await page.press(page.$('ask-yes'));
    assert.equal(page.text('ask-yes'), 'Drain all the same');
    await page.press('Cancel');
    await page.press(buttons()[1]);
    await page.press(page.$('ask-yes'));
    for (let i = 0; i < 100 && page.text('word') !== 'Healthy'; i++) { await new Promise(done => setTimeout(done, 20)); await page.pass(1); }
    assert.equal(page.text('word'), 'Healthy');
    assert.deepEqual(posts().map(r => r.path), ['/admin/gpus/2/drain', '/admin/gpus/1/drain', '/admin/gpus/2/resume']);
  },

  async 'settings are read when somebody looks'() {
    const page = await Page.open(base);
    assert.ok(!page.requests.some(r => r.path === '/props'));
    page.$('settings-box').open = true;
    page.$('settings-box').fire('toggle');
    await page.settle();
    for (const part of [/Set for this server.*queue-depth6/, /more at their defaults/, /Planned GPU memory.*21\.86 GiB/]) assert.match(page.text('settings-body'), part);
    assert.doesNotMatch(page.text('settings-body'), BROKEN);
  },

  // --- servers of other kinds
  async 'the admin token is asked for and kept nowhere'() {
    const page = await Page.open(base), button = () => page.$('gpus').querySelectorAll('button')[1];
    await page.press(button());
    assert.equal(page.$('ask-token-label').hidden, false);
    page.$('ask-token').value = 'wrong';
    await page.press(page.$('ask-yes'));
    assert.match(page.text('ask-error'), /did not accept/);
    assert.ok(page.$('ask').open);
    page.$('ask-token').value = 'the-token';
    await page.press(page.$('ask-yes'));
    assert.equal(page.$('ask').open, false);
    assert.equal(page.requests.filter(r => r.method === 'POST').at(-1).headers.Authorization, 'Bearer the-token');
    await page.pass(2);
    await page.press(button());
    assert.ok(page.$('ask-token-label').hidden, 'asked for once');
    assert.equal(page.$('ask-token').value, '');
    assert.doesNotMatch(JSON.stringify(page.storage) + page.address + visible(page), /the-token/);
    assert.ok(page.requests.filter(r => r.method !== 'POST').every(r => !r.headers), 'sent nowhere else');
    await page.press(page.$('ask-yes'));
  },

  async 'no buttons for those who may not press them'() {
    const page = await Page.open(base);
    assert.ok(page.$('gpus').querySelectorAll('button').every(b => b.hidden));
  },

  async 'a server without requests'() {
    const page = await Page.open(base);
    await page.pass(12);
    assert.equal(page.text('word'), 'Healthy');
    assert.match(page.text('answers'), /Too early to say/);
    assert.match(page.text('rows'), /No finished requests/);
    assert.match(page.text('groups'), /No finished requests/);
    assert.match(page.text('advice-list'), /Not enough to go by/);
    assert.doesNotMatch(visible(page), BROKEN);
    assert.equal((await ask('first')).status, 200);
    await page.pass(11);
    assert.equal(page.table('rows').length, 1);
    assert.equal(page.table('groups').length, 1);
    assert.doesNotMatch(visible(page), BROKEN);
  },

  async 'a server with one GPU'() {
    assert.equal((await ask('only', {user: 'solo'})).status, 200);
    const page = await Page.open(base);
    await page.pass(2);
    assert.equal(page.$('gpus').children.length, 1);
    assert.match(page.text('rows'), /solo/);
    assert.ok(page.$('f-gpu-label').hidden);
    assert.equal(page.$('timeline').querySelectorAll('rect').filter(r => r.getAttribute('class') === 't-hit').length, 1);
    assert.match(page.text('sensors-note'), /no readings/);
    assert.match(page.table('percentiles')[0].join(), /\d (ms|s)/);
    assert.doesNotMatch(visible(page), BROKEN);
  },
};

process.on('unhandledRejection', (e) => { console.log('unhandled:', e); process.exit(1); });
(async () => {
  let failed = 0;
  for (const name of process.argv.slice(3)) {
    try { await checks[name](); console.log('ok', name); } catch (e) { failed += 1; console.log(`FAILED ${name}\n${e.stack}\n`); }
  }
  process.exit(failed ? 1 : 0);
})();
