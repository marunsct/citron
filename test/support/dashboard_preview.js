// What stands in for the server in the preview (rake dashboard_preview): it
// answers what the page asks for from the data beside it. That data is a minute
// of the demo server for each scenario, played over and over, and the requests
// before it. All times in it are seconds after the start of that minute.
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('preview-data').textContent);
  const TIMES = new Set(['now', 'at', 'start', 'last', 't', 'arrived']);
  const minute = data.step * data.scenarios.healthy.frames.length, opened = Date.now() / 1000;
  let name = 'healthy', refresh = false, listed = null;

  const played = () => { const passed = Math.max(0, Date.now() / 1000 - opened), round = Math.floor(passed / minute); return {round, start: opened + round * minute, passed: passed % minute}; };
  // A copy of value with its times as of today.
  const dated = (value, start) => JSON.parse(JSON.stringify(value), (key, v) => TIMES.has(key) && typeof v === 'number' ? v + start : v);
  const record = (row) => Object.fromEntries(data.fields.map((field, i) => [field, row[i]]).filter(([, v]) => v != null));
  const earlier = data.records.map(record), logs = {};
  const log = () => logs[name] || (logs[name] = [...earlier, ...data.scenarios[name].records.map(record)].sort((a, b) => a.t - b.t));

  // As Citron::Dashboard::Timeline, up to the start of the minute.
  function timeline(seconds) {
    const scenario = data.scenarios[name], lanes = scenario.lanes.flatMap(([gpu, n]) => Array.from({length: n}, (_, slot) => ({gpu, slot, blocks: []}))), waits = [];
    const round = (v) => Math.round(v * 100) / 100;
    for (const r of [...log().filter(r => r.t >= -seconds && r.t <= 0), ...scenario.running.map(record)]) {
      if (r.arrived == null || r.prefill_ms == null || !r.v) continue;
      let t = r.arrived + seconds + ((r.parse_ms || 0) + (r.queue_ms || 0)) / 1000;
      const marks = [t, ...[(r.move_ms || 0) + (r.gpu_wait_ms || 0), r.setup_ms, r.prefill_ms, r.decode_ms, r.tail_ms].map(ms => t += (ms || 0) / 1000)];
      const waited = (r.queue_ms || 0) - (r.lost_ms || 0);
      if (waited >= 50 && marks[0] > 0) waits.push([Math.max(marks[0] - waited / 1000, 0), 1], [marks[0], -1]);
      const lane = r.slot == null || marks[5] <= 0 ? null : lanes.find(l => l.slot === r.slot && l.gpu === r.gpu);
      if (lane) lane.blocks.push({id: r.id, key: r.key, label: r.label, status: r.status, running: r.running, t: marks.map(round), stalls: r.stalls && r.stalls.map(([at, ms, cause]) => [round(marks[3] + at / 1000), round(ms / 1000), cause])});
    }
    let waiting = 0;
    const queue = [];
    for (const [at, change] of waits.sort((a, b) => a[0] - b[0])) {
      waiting += change;
      if (queue.length && queue[queue.length - 1][0] === round(at)) queue[queue.length - 1][1] = waiting; else queue.push([round(at), waiting]);
    }
    const to = played().start;
    return {from: to - seconds, to, omitted: 0, lanes, queue};
  }

  function requests(query) {
    const {round, start, passed} = played(), turn = name + round, wanted = ['status', 'gpu', 'cause', 'key', 'min_ms', 'since', 'after'].map(k => query.get(k));
    const [status, gpu, cause, key, least, since, after] = wanted;
    let list = log().filter(r => r.t <= passed);
    if (after) {
      const at = list.findIndex(r => r.id === after);
      // The minute began again: the page starts its list anew then.
      if (at < 0 || listed !== turn) return null;
      list = list.slice(at + 1);
    } else listed = turn;
    return dated(list.filter(r => (!since || r.t + start >= Number(since)) && (!status || r.status === status || r.finish_reason === status) && (!gpu || r.gpu === gpu) && (!cause || r.cache_cause === cause) &&
      (!least || (r.duration_ms || 0) >= Number(least)) && (!key || [r.key, r.label, r.id].some(v => v && v.toLowerCase().includes(key.toLowerCase())))).slice(-Number(query.get('limit') || 200)), start);
  }

  function answer(path, options) {
    const [where, search] = path.split('?'), query = new URLSearchParams(search), {round, start, passed} = played(), scenario = data.scenarios[name];
    if (options.method === 'POST') { note('Nothing was done: this is only a preview.'); return [409, {error: {message: 'This is a preview with made-up data, so there is no GPU to change.'}}]; }
    if (where === '/stats/now') {
      const frame = scenario.frames[Math.min(Math.floor(passed / data.step), scenario.frames.length - 1)];
      if (refresh) { refresh = false; setTimeout(() => { for (const group of ['windows', 'spans']) for (const b of document.getElementById(group).querySelectorAll('button')) if (b.getAttribute('aria-pressed') === 'true') b.click(); }, 20); }
      return [200, {...frame, now: start + passed, uptime_s: frame.uptime_s + round * minute, logged: frame.logged + 1000 * round}];
    }
    if (where === '/stats/window') {
      const minutes = Number(query.get('minutes')), sizes = Object.keys(scenario.windows).map(Number), size = sizes.reduce((a, b) => Math.abs(b - minutes) < Math.abs(a - minutes) ? b : a);
      return [200, {...dated(scenario.windows[size], start), now: start + passed}];
    }
    if (where === '/stats/timeline') return [200, timeline(Number(query.get('seconds')))];
    if (where === '/stats/requests') { const list = requests(query); return list ? [200, list] : [404, {}]; }
    if (where.startsWith('/stats/requests/')) { const found = log().find(r => r.id === decodeURIComponent(where.slice(16))); return found ? [200, dated(found, start)] : [404, {}]; }
    return where === '/props' ? [200, data.props] : [404, {}];
  }
  window.fetch = async (path, options = {}) => { const [status, body] = answer(String(path), options); return {ok: status === 200, status, json: async () => body}; };

  // Inside another page the address may not be ours to change.
  const replace = history.replaceState.bind(history);
  history.replaceState = (...all) => { try { replace(...all); } catch (e) { /* then it stays */ } };
  const note = (words) => { document.getElementById('preview-note').textContent = words; };
  document.addEventListener('click', (e) => {
    for (let n = e.target; n && n.getAttribute; n = n.parentNode) if (/^\//.test(n.getAttribute('href') || '')) { e.preventDefault(); return note('There is no server behind this preview, so that link leads nowhere.'); }
  });
  const buttons = document.getElementById('preview-scenarios').querySelectorAll('button');
  for (const button of buttons) button.addEventListener('click', () => {
    name = button.getAttribute('data-scenario');
    refresh = true;
    note(data.scenarios[name].help);
    for (const b of buttons) b.setAttribute('aria-pressed', String(b === button));
  });
  note(data.scenarios[name].help);
})();
