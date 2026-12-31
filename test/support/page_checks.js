'use strict';
// Checks of the dashboard's page, run by test/dashboard_page_test.rb:
//   node page_checks.js BASE NAME...
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {Page} = require('./page_dom.js');

const base = process.argv[2];
const BROKEN = /undefined|NaN|\[object|null|Infinity/;
const visible = (page) => page.document.querySelector('body').childNodes.filter(n => n.tagName !== 'script').map(n => n.textContent).join('\n');
const ask = (key, body = {}) => fetch(base + '/v1/chat/completions', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({messages: [{role: 'user', content: 'Hi'}], prompt_cache_key: key, max_tokens: 3, ...body})});
const charts = (page) => page.$('charts').children;
const last = (page) => page.requests.at(-1).path;

const preview = () => {
  const html = fs.readFileSync(base, 'utf8');
  return {html, said: JSON.parse(fs.readFileSync(base + '.said', 'utf8')), open: (options) => Page.open(null, '', {html, ...options})};
};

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
    // Nothing at all still needs an axis with two ends.
    for (const max of [0, 1e-9]) assert.equal(nice(max), 1);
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
    const long = {waiting: 1, oldest_ms: 2500};
    assert.match(says(now({queue: long})), /^Full .*need a larger slot/);
    assert.equal(says(now({queue: {...long, reserved: 1}}, {busy: 4}, {busy: 3})), 'Full | warn | 7 of 8 slots in use, 1 waiting (the first for 2.5 s). The free one is kept for requests of high priority.');
    assert.match(says(now({queue: {...long, reserved: 1}}, {busy: 4}, {busy: 2})), /need a larger slot/);
    // One that waits for a moment is no news either, unless it goes on like that.
    const moment = {queue: {waiting: 1, oldest_ms: 300}};
    assert.equal(says(now(moment, ...full)), 'Healthy | good | 8 of 8 slots in use, 1 waiting (the first for 300 ms). Nothing refused in the last hour.');
    assert.match(says(now({...moment, last_minute: {queue_seconds: 5.5}}, ...full)), /^Full /);
    assert.match(says(now({last_minute: {queue_seconds: 40}}, ...full)), /^Full .*the next request waits/);
    assert.match(says(now({queue: {waiting: 0, reserved: 1}, last_minute: {queue_seconds: 40}}, {busy: 4}, {busy: 3})), /^Full .*7 of 8 slots in use, nothing waits: every slot but the one for requests of high priority/);
    assert.match(says(now({last_minute: {queue_seconds: 40}})), /^Healthy/, 'it was full');
    const failed = {state: 'failed', busy: 0, error: 'GPU memory is full'};
    assert.equal(says(now({health: 'degraded'}, {}, failed)), 'Degraded | warn | GPU 2 failed: GPU memory is full. GPU 1 serves: 2 of 4 slots in use, nothing waits.');
    assert.match(says(now({health: 'degraded'}, {}, {state: 'draining', busy: 1})), /GPU 2 is being drained \(1 request left\)\. GPU 1 serves: 2 of 4/);
    assert.equal(says(now({health: 'loading'}, {}, {state: 'loading', busy: 0})), 'Loading | warn | GPU 2 loads the model. GPU 1 serves: 2 of 4 slots in use, nothing waits.');
    assert.equal(says(now({health: 'loading'}, {state: 'loading', busy: 0}, {state: 'loading', busy: 0})), 'Loading | warn | GPU 1 and GPU 2 load the model. Requests wait until it is ready.');
    assert.match(says(now({health: 'failed'}, failed, failed)), /^Down \| bad \| No GPU serves/);
    assert.match(says(now({health: 'drained'}, {state: 'drained'}, {state: 'drained'})), /^Out of service \| bad/);
    assert.equal(says(now({health: 'stopping'})), 'Stopping | warn | The server is shutting down. It lets 3 requests finish first; new requests are refused.');
  },

  // Whatever the window says, which may be of some time ago.
  async 'the answers agree with the first line'() {
    const page = await Page.open(base), {status, answers} = page.global.citronPage;
    const now = await (await fetch(base + '/stats/now')).json(), w = {...await (await fetch(base + '/stats/window')).json(), minutes: 60, refused: {queue_full: 2}};
    const gpus = (...changes) => now.gpus.map((g, i) => ({...g, busy: 1, ...changes[i]}));
    const at = (d) => ({...now, now: w.now + 1, gpus: gpus(), queue: {waiting: 0, depth: 8}, last_hour: {seconds: 3600, refused: 0}, last_minute: {full_share: [0, 0], refused: 0}, ...d});
    const full = at({gpus: gpus({busy: 4}, {busy: 4}), queue: {waiting: 6, oldest_ms: 9000}, last_hour: {seconds: 3600, refused: 16}, last_minute: {full_share: [1, 1], refused: 16}});
    assert.match(status(full).join(), /^Full.*16 requests refused in the last hour/);
    const calm = {...w, saturation: {...w.saturation, gpus: w.saturation.gpus.map(g => ({...g, full_share: 0}))}};
    for (const window of [w, calm]) {
      const [, figure, sentence] = answers(window, full)[0];
      assert.equal(figure, 'Full now');
      assert.match(sentence, /^6 requests wait now\. In the last hour .* 16 requests refused\.$/);
      assert.doesNotMatch(sentence, /always free|Nothing/);
    }
    assert.match(answers(calm, at({}))[0][2], /A slot was always free\. Nothing was refused\.$/);
    assert.doesNotMatch(answers(calm, at({last_minute: {full_share: [0.3, 0]}}))[0][2], /always free/);
    // Another window and another hour: neither is below what is known for sure.
    const quarter = {...calm, minutes: 15, refused: {}}, day = {...calm, minutes: 1440};
    assert.match(answers(quarter, full)[0][2], /In the last 15 minutes .* 16 requests refused/);
    assert.match(answers(quarter, at({last_hour: {seconds: 3600, refused: 9}}))[0][2], /Nothing was refused/);
    assert.match(answers(day, full)[0][2], /16 requests refused/);
    assert.match(answers({...day, refused: {queue_full: 40, unauthorized: 9}}, full)[0][2], /40 requests refused/);
    // Out of service, and what there is to do about it.
    const out = {state: 'failed', busy: 0, error: 'GPU memory is full'}, one = at({health: 'degraded', gpus: gpus({}, out)}), none = at({health: 'failed', gpus: gpus(out, out)});
    assert.match(answers(w, one)[0][2], /^Only GPU 1 serves now\./);
    assert.deepEqual([answers(w, one)[3][1], answers(w, one)[3][3]], ['Bring back GPU 2', 'now']);
    assert.equal(answers(calm, none)[0][1], 'Not serving');
    assert.match(answers(calm, none)[0][2], /^No GPU serves now, so every request is refused/);
    assert.doesNotMatch(answers({...calm, refused: {}}, {...none, last_hour: {seconds: 3600, refused: 0}})[0][2], /Nothing was refused|always free/);
    assert.equal(answers(w, none)[3][1], 'Bring back GPU 1 and GPU 2');
    // No room to spare while it is full.
    const spare = {...w, advice: {requests: 100, needed: 50, items: [{id: 'idle', level: 'info', title: 'The server has room to spare', text: '', try: 'Send more.'}]}};
    assert.equal(answers(spare, at({}))[3][1], 'The server has room to spare');
    assert.equal(answers(spare, full)[3][1], 'Nothing stands out');
    // Names keep their capitals inside a sentence.
    const share = {...w.slow_first_tokens, share: {queue: 0.1, gpu_wait: 0.6, prefill_own: 0.3}};
    assert.match(answers({...w, slow_first_tokens: share}, at({}))[1][2], /70% of that was waiting, mostly for the GPU\.$/);
    // What was added up a while ago says when that was.
    const late = answers(w, at({now: w.at + 40}));
    for (const i of [1, 2]) assert.match(late[i][2], / As of \d\d:\d\d:\d\d( [AP]M)?\.$/);
    for (const answer of answers(w, at({now: w.at + 14}))) assert.doesNotMatch(answer[2], /As of/);
  },

  async 'an incident shows at once'() {
    const page = await Page.open(base);
    await page.pass(1);
    const link = page.$('answers').children[0].querySelector('a');
    link.focus();
    page.change = (path, d) => path !== '/stats/now' ? d : {...d, queue: {...d.queue, waiting: 3, oldest_ms: 5000}, gpus: d.gpus.map(g => ({...g, busy: g.slots})), last_hour: {seconds: 3600, refused: 21}, last_minute: {...d.last_minute, refused: 21}};
    await page.pass(1);
    assert.equal(page.text('word'), 'Full');
    assert.match(page.text('answers'), /Full now3 requests wait now\..* 21 requests refused/);
    assert.equal(page.document.activeElement, link, 'the answers change in place');
  },

  async 'numbers that are kept say of when they are'() {
    const page = await Page.open(base), asof = () => page.document.querySelectorAll('[data-asof]').map(n => n.textContent).filter(Boolean);
    let ago = 0;
    page.change = (path, d) => path.startsWith('/stats/window') ? {...d, at: d.now - ago, series: {...d.series, now: d.now - ago}} : d;
    await page.press('15 min');
    assert.deepEqual(asof(), []);
    assert.doesNotMatch(page.text('requests-sub') + page.text('answers'), /as of/i);
    assert.equal(charts(page)[0].querySelector('svg').querySelectorAll('text').at(-1).textContent, 'now');
    ago = 100;
    await page.pass(11);
    assert.equal(asof().length, 3);
    for (const words of [...asof(), page.text('requests-sub'), page.$('answers').children[1].textContent]) assert.match(words, /as of \d\d:\d\d:\d\d/i);
    const ends = charts(page).map(c => c.querySelector('svg').querySelectorAll('text').at(-1).textContent);
    assert.ok(ends.every(t => /^\d\d:\d\d/.test(t)), ends.join());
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
    assert.match(page.text('sentence'), /cannot be reached\. Not updated since \d\d:\d\d:\d\d.*: everything below is from then\. Trying again/);
    assert.ok(page.$('main').classList.contains('old'));
    assert.ok(page.table('rows').length > 1);
    page.down = false;
    await page.pass(12);
    assert.equal(page.text('word'), 'Healthy');
    assert.ok(!page.$('main').classList.contains('old'));
  },

  // A tunnel that goes silent, or a server that hangs: no answer and no error.
  async 'a server that goes silent'() {
    const page = await Page.open(base);
    await page.pass(2);
    page.hangs = /./;
    await page.pass(7);
    assert.equal(page.text('word'), 'No answer');
    assert.match(page.text('sentence'), /^The server does not answer\. Not updated since/);
    await page.pass(600);
    assert.equal(page.text('word'), 'No answer');
    assert.equal(page.document.title, 'No answer | Citron');
    assert.ok(page.timers.length > 0, 'it goes on trying');
    page.hangs = null;
    let from = page.requests.length;
    await page.pass(20);
    assert.equal(page.text('word'), 'Healthy');
    // Everything is fetched again, not only the state.
    for (const what of ['window', 'timeline', 'requests']) assert.ok(page.requests.slice(from).some(r => r.path.startsWith('/stats/' + what)), what);
    // A window that never comes does not hold up another one.
    page.hangs = /window\?minutes=1440/;
    await page.press('24 h');
    assert.ok(page.$('main').classList.contains('stale'));
    await page.press('6 h');
    assert.ok(page.requests.some(r => r.path === '/stats/window?minutes=360'));
    assert.match(page.document.querySelector('[data-window]').textContent, /last 6 hours|on record/);
    assert.ok(!page.$('main').classList.contains('stale'));
    assert.ok(page.$('notice').hidden);
  },

  async 'parts that fail are asked for less and less, and say so'() {
    const page = await Page.open(base), count = (from, what) => page.requests.slice(from).filter(r => r.path.startsWith('/stats/' + what)).length;
    await page.pass(2);
    assert.ok(page.$('notice').hidden);
    page.fails = /window|timeline|requests/;
    // The page's clock runs ahead of the server's by the seconds passed here,
    // which take far less: let the server's go along.
    const later = (path, d) => path === '/stats/now' ? {...d, now: page.clock / 1000} : d;
    page.change = later;
    let from = page.requests.length;
    await page.pass(300);
    assert.equal(page.text('word'), 'Healthy');
    // After 10 s, then 10, 20, 40, 80 and 160 more.
    for (const what of ['window', 'timeline']) assert.ok(count(from, what) >= 4 && count(from, what) <= 7, `${what}: ${count(from, what)}`);
    assert.match(page.text('notice'), /The numbers below are not updated since \d\d:\d\d:\d\d.*: the server answered 500\..*The timeline below is not updated since .*tries again/);
    assert.match(page.document.querySelectorAll('[data-asof]').map(n => n.textContent).join(), /as of.*as of.*as of.*as of.*as of/);
    // A list that fails is not asked for every second either.
    page.change = (path, d) => path === '/stats/now' ? {...later(path, d), logged: d.logged + 1} : d;
    from = page.requests.length;
    await page.pass(120);
    assert.ok(count(from, 'requests') >= 3 && count(from, 'requests') <= 6, String(count(from, 'requests')));
    assert.match(page.text('notice'), /The list of requests below is not updated since/);
    // Another window is asked for at once; what stays says what it is.
    await page.press('24 h');
    assert.match(page.text('notice'), /The numbers of the last 24 hours could not be read: the server answered 500\. Below are still those of/);
    assert.ok(!page.$('main').classList.contains('stale'));
    page.fails = null; page.change = null;
    await page.pass(301);
    assert.ok(page.$('notice').hidden, page.text('notice'));
    assert.match(page.document.querySelector('[data-window]').textContent, /24 hours|on record/);
  },

  // Who hides the tab for half an hour misses more than one answer holds.
  async 'the list has no holes'() {
    const page = await Page.open(base, '?minutes=1440');
    const all = await (await fetch(base + '/stats/requests?limit=700')).json(), old = all[0].id;
    let given = null;
    page.change = (path, d) => {
      if (path === '/stats/now') return {...d, logged: d.logged + 1};
      if (path.includes('after=')) { given = path; return all.slice(1, 201); }
      return d;
    };
    await page.pass(2);
    assert.ok(given, 'asked for those since');
    const next = page.requests[page.requests.findIndex(r => r.path === given) + 1];
    assert.match(next.path, /^\/stats\/requests\?.*since=/);
    assert.equal(page.table('rows').length, 200);
    assert.ok(old);
  },

  async 'tables stay when they are read'() {
    const page = await Page.open(base);
    await page.pass(1);
    const plot = charts(page)[0];
    await page.press(plot.querySelector('button'));
    await page.press('Table', page.$('time'));
    const rows = () => [plot.querySelector('tbody'), page.$('timeline').querySelector('tbody'), plot.querySelector('tbody').children[5], page.$('timeline').querySelector('tbody').children[5]];
    const before = rows(), asked = page.requests.length;
    await page.pass(11);
    assert.ok(page.requests.slice(asked).some(r => r.path.startsWith('/stats/timeline')));
    const after = rows();
    // At a new minute or a new request the rows move, but they stay the same nodes.
    for (const i of [0, 1]) assert.equal(after[i], before[i]);
    for (const i of [2, 3]) assert.ok(after[i - 2].contains(before[i]));
    await page.press(plot.querySelector('button'));
    assert.ok(plot.querySelector('svg'));
    await page.press('Table', page.$('time'));
    assert.ok(page.$('timeline').querySelector('svg'));
  },

  async 'links lead to what is below the first line'() {
    const page = await Page.open(base), style = page.document.documentElement.style;
    page.$('top').high = 118;
    page.resize(page.$('top'));
    assert.equal(style.scrollPaddingTop, '126px');
    // On a phone the header is no box of its own, and its first line sticks.
    page.$('top').high = 0; page.$('state').high = 84;
    page.resize(page.$('state'));
    assert.equal(style.scrollPaddingTop, '92px');
  },

  async 'phases differ, and colours mean phases'() {
    const page = await Page.open(base);
    const looks = charts(page).map(c => c.querySelectorAll('path').map(p => p.getAttribute('class')).join());
    assert.deepEqual(looks, ['area c-decode,line c-decode', 'area c-prefill,line c-prefill', 'area c-count,line c-count,line c-wait', 'area c-count,line c-count', 'area c-count,line c-count']);
    assert.ok(page.$('timeline').querySelectorAll('rect').filter(r => r.getAttribute('class') === 't-gap').length > page.$('timeline').querySelectorAll('rect').filter(r => r.getAttribute('class') === 't-hit').length);
  },

  async 'a GPU that is out of service is not called busy'() {
    const page = await Page.open(base);
    page.change = (path, d) => path === '/stats/now' ? {...d, gpus: d.gpus.map((g, i) => i ? {...g, state: 'drained', busy: 0} : g), last_minute: {...d.last_minute, seconds: 60, busy_share: [0.5, 0.99]}} : d;
    await page.pass(1);
    assert.match(page.text('now-sub'), /slots used: GPU 1 50%, GPU 2 out of service\./);
  },

  async 'keyboard and screen reader'() {
    const page = await Page.open(base);
    const plot = charts(page)[2].querySelector('svg');
    assert.equal(plot.getAttribute('tabindex'), '0');
    plot.focus();
    for (const key of ['ArrowLeft', 'ArrowLeft', 'Home', 'ArrowRight', 'End']) assert.ok(plot.fire('keydown', {key}).prevented);
    await page.pass(1.1);
    assert.match(page.text('say'), /to (now|[\d:]+( [AP]M)?): Slots in use [\d.]+, Waiting [\d.]+/);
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

  // Here base is the file of the preview, and beside it is what the servers said.
  async 'the preview works without a server'() {
    const {html, open} = preview(), page = await open(), scenarios = page.$('preview-scenarios').querySelectorAll('button');
    await page.pass(3);
    assert.equal(page.text('word'), 'Healthy');
    assert.equal(page.$('answers').children.length, 4);
    assert.equal(charts(page).length, 5);
    for (const chart of charts(page)) assert.match(chart.querySelectorAll('path').at(-1).getAttribute('d') + chart.querySelectorAll('path').at(-2).getAttribute('d'), /^M[\d.]+,[\d.]+L/);
    for (const id of ['percentiles', 'cards', 'misses', 'rows', 'groups', 'sensors', 'memory']) assert.ok(page.table(id).length > 1, id);
    assert.doesNotMatch(visible(page).replace(/\{"step".*\n/, ''), BROKEN);
    // Every row and every block of the timeline has its request.
    for (const row of [0, 3, 9]) {
      await page.press(page.$('rows').children[row].querySelector('button'));
      assert.match(page.$('rows').children[row + 1].textContent, /Took|went away|Failed|Refused/);
      await page.press(page.$('rows').children[row].querySelector('button'));
    }
    const line = page.$('timeline').querySelector('svg');
    line.focus();
    for (let i = 0; i < 12; i++) line.fire('keydown', {key: 'ArrowLeft'});
    line.fire('keydown', {key: 'Enter'});
    await page.settle();
    assert.match(page.address, /open=/);
    assert.match(page.text('rows'), /whole record/);
    for (const [label, minutes] of [['15 min', 15], ['6 h', 360], ['24 h', 1440]]) {
      await page.press(label);
      assert.match(page.document.querySelector('[data-window]').textContent, new RegExp({15: '15 minutes', 360: '6 hours', 1440: '24 hours'}[minutes]));
    }
    for (const label of ['3 min', '30 min']) { await page.press(label); assert.ok(page.$('timeline').querySelectorAll('rect').filter(r => r.getAttribute('class') === 't-hit').length > 8, label); }
    page.$('f-status').value = 'refused'; page.$('f-status').fire('change');
    await page.settle();
    assert.ok(page.table('rows').length > 0 && page.table('rows').every(r => /^refused/.test(r[1])));
    await page.press('Clear filters');
    page.$('settings-box').open = true; page.$('settings-box').fire('toggle');
    await page.settle();
    assert.match(page.text('settings-body'), /cache-size.*Planned GPU memory/);
    // The other scenarios, the whole page at once.
    await page.press(scenarios[1]);
    await page.pass(2);
    assert.equal(page.text('word'), 'Full');
    assert.match(page.text('answers'), /Full now/);
    assert.match(page.text('preview-note'), /More agents than slots/);
    await page.press(scenarios[2]);
    await page.pass(2);
    assert.equal(page.text('word'), 'Degraded');
    assert.match(page.text('answers'), /Bring back GPU 2/);
    assert.ok(page.$('notice').hidden);
    assert.equal(page.requests.length, 0, 'nothing is asked of anybody');
    assert.ok(html.length > 200000);
  },

  async 'the preview is of today, whenever that is'() {
    const {open} = preview();
    for (const days of [0, 400]) {
      const clock = Date.now() + days * 86400000, page = await open({clock}), time = (ms) => new Date(ms).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'});
      const near = (words, seconds) => assert.ok(Array.from({length: seconds}, (_, s) => time(page.clock - 1000 * s)).includes(words), `${words} is not within ${seconds} s of ${time(page.clock)}`);
      await page.pass(1);
      near(page.table('rows')[0][0], 60);
      near(/as of ([\d:]+( [AP]M)?)/.exec(page.text('time-sub'))[1], 10);
      // The minute goes round, and the list goes with it.
      await page.pass(200);
      near(page.table('rows')[0][0], 60);
      assert.equal(page.text('word'), 'Healthy');
      assert.ok(page.$('notice').hidden, page.text('notice'));
      assert.ok(page.table('rows').length >= 200);
    }
  },

  async 'the preview changes nothing and leads nowhere'() {
    const page = await preview().open({sandboxed: true}), drain = page.$('gpus').querySelectorAll('button')[1];
    await page.pass(1);
    await page.press(drain);
    assert.match(page.text('ask-h'), /Drain GPU 2/);
    await page.press(page.$('ask-yes'));
    assert.match(page.text('ask-error'), /preview with made-up data/);
    assert.match(page.text('preview-note'), /Nothing was done/);
    await page.press('Cancel');
    for (const link of page.$('links').querySelectorAll('a')) {
      page.$('preview-note').textContent = '';
      let stopped = false;
      for (const f of page.document.listeners.click) f({target: link, preventDefault: () => { stopped = true; }});
      assert.ok(stopped);
      assert.match(page.text('preview-note'), /no server behind/);
    }
    // Neither an address nor storage of its own: everything else works.
    await page.press('24 h');
    await page.press('Dark');
    assert.match(page.document.querySelector('[data-window]').textContent, /24 hours/);
    assert.equal(page.document.documentElement.getAttribute('data-theme'), 'dark');
    assert.equal(page.requests.length, 0);
  },

  // Its timeline is put together in the page, and has to be the server's.
  async 'the timeline of the preview is that of the server'() {
    const {said, open} = preview(), page = await open(), names = Object.keys(said), scenarios = page.$('preview-scenarios').querySelectorAll('button');
    for (const [i, name] of names.entries()) {
      scenarios[i].click();
      const made = await (await page.global.fetch('/stats/timeline?seconds=600')).json(), theirs = said[name];
      assert.deepEqual(made.lanes.map(l => [l.gpu, l.slot]), theirs.lanes.map(l => [l.gpu, l.slot]));
      for (const [l, lane] of made.lanes.entries()) {
        const blocks = new Map(theirs.lanes[l].blocks.map(b => [b.id, b]));
        assert.ok(Math.abs(lane.blocks.length - blocks.size) <= 1);
        for (const b of lane.blocks) {
          const other = blocks.get(b.id);
          if (!other) continue;
          assert.deepEqual([b.label, b.status], [other.label, other.status]);
          // The three servers did not start at the very same moment, and the day before is that of the first.
          const apart = b.t[0] - other.t[0];
          assert.ok(Math.abs(apart) < 2, `${name}: ${b.id} is ${apart} s off`);
          if (!b.running) b.t.forEach((t, k) => assert.ok(Math.abs(t - apart - other.t[k]) < 0.05, `${name}: mark ${k} of ${b.id}, ${t} for ${other.t[k]}`));
          assert.equal((b.stalls || []).length, (other.stalls || []).length);
        }
      }
      // Seconds of waiting, all together.
      const waited = ({queue}) => queue.reduce((sum, [at, n], i) => sum + n * ((i + 1 < queue.length ? queue[i + 1][0] : 600) - at), 0);
      assert.ok(Math.abs(waited(made) - waited(theirs)) <= 3 + 0.05 * waited(theirs), `${name}: ${waited(made)} for ${waited(theirs)}`);
      assert.ok(made.queue.every(([, n]) => n >= 0));
    }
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
