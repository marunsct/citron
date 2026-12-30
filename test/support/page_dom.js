'use strict';
// As much of a browser as the dashboard's script needs, to run it under node:
// a strict HTML parser, elements with text, attributes and events, and a clock
// that moves when the test says so. No layout: every element is 800 pixels wide.

const VOID = new Set(['meta', 'link', 'input', 'br', 'img', 'hr']);
const RAW = new Set(['script', 'style', 'title']);

class Text {
  constructor(document, data) { this.ownerDocument = document; this.nodeType = 3; this.data = String(data); this.parentNode = null; }
  get textContent() { return this.data; }
  get nextSibling() { return sibling(this); }
  remove() { detach(this); }
}
const sibling = (node) => { const all = node.parentNode ? node.parentNode.childNodes : []; return all[all.indexOf(node) + 1] || null; };
const detach = (node) => {
  if (!node.parentNode) return;
  const all = node.parentNode.childNodes;
  all.splice(all.indexOf(node), 1);
  node.parentNode = null;
  // A browser takes the focus from what leaves the page.
  const active = node.ownerDocument.activeElement;
  if (active && node.nodeType === 1 && node.contains(active)) { node.ownerDocument.activeElement = null; active.fire('blur'); }
};

class Element {
  constructor(document, tag) {
    this.ownerDocument = document; this.nodeType = 1; this.tagName = tag; this.childNodes = []; this.parentNode = null; this.attributes = {}; this.listeners = {}; this.style = {cssText: ''};
    this.dataset = new Proxy({}, {get: (_, k) => this.attributes['data-' + String(k)], set: (_, k, v) => { this.attributes['data-' + k] = String(v); return true; }});
    this.classList = {add: (c) => { if (!this.classList.contains(c)) this.className = (this.className + ' ' + c).trim(); }, remove: (c) => { this.className = this.className.split(' ').filter(x => x !== c).join(' '); }, contains: (c) => this.className.split(/\s+/).includes(c)};
    this.open = false; this.disabled = false; this.checked = false; this.typed = null;
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; }
  removeAttribute(k) { delete this.attributes[k]; }
  get id() { return this.attributes.id || ''; }
  get className() { return this.attributes.class || ''; }
  set className(v) { this.attributes.class = String(v); }
  get hidden() { return 'hidden' in this.attributes; }
  set hidden(v) { if (v) this.attributes.hidden = ''; else delete this.attributes.hidden; }
  get firstChild() { return this.childNodes[0] || null; }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  get nextSibling() { return sibling(this); }
  get textContent() { return this.childNodes.map(n => n.textContent).join(''); }
  set textContent(v) { this.replaceChildren(...(v === '' ? [] : [String(v)])); }
  set innerHTML(_v) { throw new Error('the page must not write HTML'); }
  get clientWidth() { return 800; }
  get offsetHeight() { return this.high ?? 40; }
  get value() {
    if (this.tagName !== 'select') return this.typed ?? '';
    const options = this.all(n => n.tagName === 'option').map(o => o.getAttribute('value'));
    return this.typed != null && options.includes(this.typed) ? this.typed : options[0] ?? '';
  }
  set value(v) { this.typed = String(v); }
  append(...kids) { for (const kid of kids) this.insertBefore(kid.nodeType ? kid : new Text(this.ownerDocument, kid), null); }
  insertBefore(node, before) {
    if (before && before.parentNode !== this) throw new Error('insertBefore: not a child of this node');
    if (node.contains && node.contains(this)) throw new Error('a node cannot hold itself');
    detach(node);
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, node);
    node.parentNode = this;
    return node;
  }
  replaceChildren(...kids) { for (const old of [...this.childNodes]) detach(old); this.append(...kids); }
  remove() { detach(this); }
  contains(node) { for (let n = node; n; n = n.parentNode) if (n === this) return true; return false; }
  all(test) { return this.children.flatMap(kid => [...(test(kid) ? [kid] : []), ...kid.all(test)]); }
  querySelectorAll(selector) {
    const [, tag, , attribute] = /^([a-z0-9]*)(\[([a-z-]+)\])?$/.exec(selector) || (() => { throw new Error('selector: ' + selector); })();
    return this.all(n => (!tag || n.tagName === tag) && (!attribute || attribute in n.attributes));
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  addEventListener(name, f) { (this.listeners[name] ||= []).push(f); }
  // Runs the listeners here and above.
  fire(name, details = {}) {
    const event = {type: name, target: this, preventDefault() { this.prevented = true; }, ...details};
    for (let n = this; n; n = name === 'blur' ? null : n.parentNode) { for (const f of n.listeners[name] || []) f(event); if (name === 'click' && typeof n.onclick === 'function') n.onclick(event); }
    return event;
  }
  click() { if (!this.disabled) this.fire('click'); }
  focus() { const before = this.ownerDocument.activeElement; if (before === this) return; this.ownerDocument.activeElement = this; if (before) before.fire('blur'); }
  scrollIntoView() { this.ownerDocument.scrolled = this; }
  getBoundingClientRect() { return {left: 0, top: 0, width: 800, height: 40}; }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

// Throws where the markup is not what it seems: an end tag that does not match,
// an ID that is there twice.
function parse(html) {
  const document = {nodeType: 9, activeElement: null, hidden: false, listeners: {}, addEventListener(name, f) { (this.listeners[name] ||= []).push(f); }};
  const root = new Element(document, '#root'), open = [root], ids = {};
  let at = 0;
  const end = () => open[open.length - 1];
  while (at < html.length) {
    if (html.startsWith('<!--', at)) { at = html.indexOf('-->', at) + 3; continue; }
    if (/^<!doctype/i.test(html.slice(at, at + 9))) { at = html.indexOf('>', at) + 1; continue; }
    const tag = /^<(\/?)([a-z0-9]+)((?:\s+[a-zA-Z:-]+(?:="[^"]*")?)*)\s*>/.exec(html.slice(at, at + 4000));
    if (!tag) {
      if (html[at] === '<') throw new Error('malformed tag: ' + html.slice(at, at + 60));
      const next = html.indexOf('<', at), text = html.slice(at, next < 0 ? html.length : next);
      if (text.trim()) end().append(new Text(document, text.replace(/\s+/g, ' ')));
      at += text.length;
      continue;
    }
    at += tag[0].length;
    if (tag[1]) {
      if (end().tagName !== tag[2]) throw new Error(`</${tag[2]}> closes <${end().tagName}>`);
      open.pop();
      continue;
    }
    const node = new Element(document, tag[2]);
    for (const [, k, , v] of tag[3].matchAll(/([a-zA-Z:-]+)(="([^"]*)")?/g)) { if (k in node.attributes) throw new Error(`attribute ${k} is there twice`); node.attributes[k] = v ?? ''; }
    if (node.id) { if (ids[node.id]) throw new Error('ID is there twice: ' + node.id); ids[node.id] = node; }
    end().append(node);
    if (RAW.has(node.tagName)) {
      const stop = html.indexOf(`</${node.tagName}>`, at);
      node.append(new Text(document, html.slice(at, stop)));
      at = stop + node.tagName.length + 3;
    } else if (!VOID.has(node.tagName)) open.push(node);
  }
  if (open.length > 1) throw new Error('never closed: ' + open.slice(1).map(n => n.tagName));
  document.root = root;
  document.documentElement = root.querySelector('html');
  document.getElementById = (id) => ids[id] || null;
  document.createElement = (name) => new Element(document, name);
  document.createElementNS = (_, name) => new Element(document, name);
  document.querySelectorAll = (s) => root.querySelectorAll(s);
  document.querySelector = (s) => root.querySelector(s);
  document.title = root.querySelector('title').textContent;
  return document;
}

// The page of the server at base, running. #settle waits until everything it
// asked for has arrived; #pass lets seconds go by. What it asks for goes
// wrong where down, hangs or fails (patterns of paths) say so, and is another
// where change(path, answer) gives one.
class Page {
  // html: a page that has no server, which then answers itself. sandboxed: as
  // inside a page that lets it have neither an address nor storage. clock: when
  // it is opened.
  static async open(base, search = '', {html, sandboxed = false, clock = Date.now()} = {}) {
    const page = new Page();
    Object.assign(page, {base, html: html || await (await fetch(base + '/dashboard')).text(), requests: [], timers: [], clock, pending: 0, storage: {}, address: search, down: false, observed: []});
    const document = page.document = parse(page.html);
    const scripts = document.querySelectorAll('script').filter(s => !s.getAttribute('type')).map(s => s.textContent);
    const late = (f, ms) => { page.timers.push({f, at: page.clock + (ms || 0), id: ++page.ids}); return page.ids; };
    page.ids = 0;
    const denied = () => { throw new DOMException('denied', 'SecurityError'); };
    const storage = sandboxed ? {getItem: denied, setItem: denied, removeItem: denied} : {getItem: (k) => page.storage[k] ?? null, setItem: (k, v) => { page.storage[k] = v; }, removeItem: (k) => { delete page.storage[k]; }};
    const location = {get search() { return page.address; }, pathname: '/dashboard', hash: ''};
    const history = {replaceState: sandboxed ? denied : (_s, _t, url) => { page.address = url.includes('?') ? url.slice(url.indexOf('?')) : ''; }};
    class Clock extends Date { constructor(...a) { super(...(a.length ? a : [page.clock])); } static now() { return page.clock; } }
    const load = async (path, options = {}) => {
      page.requests.push({path, ...options});
      // A connection that goes silent: only whoever asked can end it.
      if (page.hangs && page.hangs.test(path)) return new Promise((_, no) => options.signal && options.signal.addEventListener('abort', () => no(new DOMException('aborted', 'AbortError'))));
      if (page.fails && page.fails.test(path)) return {ok: false, status: 500, json: async () => ({error: {message: 'boom'}})};
      page.pending += 1;
      try {
        if (page.down) throw new TypeError('fetch failed');
        const res = await fetch(base + path, {...options, cache: undefined}), body = await res.text();
        const change = page.change || ((_, answer) => answer);
        return {ok: res.ok, status: res.status, json: async () => change(path, JSON.parse(body))};
      } finally { page.pending -= 1; }
    };
    class ResizeObserver { constructor(f) { this.f = f; } observe(target) { page.observed.push([this.f, target]); } }
    const names = ['window', 'ResizeObserver', 'document', 'location', 'history', 'localStorage', 'fetch', 'setTimeout', 'clearTimeout', 'Date', 'innerWidth', 'globalThis'];
    page.global = {fetch: load};
    for (const script of scripts) new Function(...names, script)(page.global, ResizeObserver, document, location, history, storage, (...request) => page.global.fetch(...request), late, (id) => { page.timers = page.timers.filter(t => t.id !== id); }, Clock, page.width || 1280, page.global);
    await page.settle();
    return page;
  }
  $(id) { const node = this.document.getElementById(id); if (!node) throw new Error('no element ' + id); return node; }
  text(id) { return this.$(id).textContent; }
  async settle() {
    let calm = 0;
    while (calm < 3) { await new Promise(done => setTimeout(done, 2)); calm = this.pending ? 0 : calm + 1; }
  }
  async pass(seconds) {
    const until = this.clock + 1000 * seconds;
    for (;;) {
      this.timers.sort((a, b) => a.at - b.at);
      if (!this.timers.length || this.timers[0].at > until) break;
      const timer = this.timers.shift();
      this.clock = Math.max(this.clock, timer.at);
      timer.f();
      await this.settle();
    }
    this.clock = until;
  }
  // As if the size of node had changed.
  resize(node) { for (const [f, target] of this.observed) if (target === node) f([{target}]); }
  // The table rows of a body, as lists of cell texts.
  table(id) { return this.$(id).children.filter(n => n.tagName === 'tr').map(row => row.children.map(cell => cell.textContent)); }
  button(name, within = this.document.root) {
    const all = within.querySelectorAll('button').filter(b => b.textContent === name && !b.hidden);
    if (!all.length) throw new Error('no button ' + name);
    return all[0];
  }
  async press(node) { (typeof node === 'string' ? this.button(node) : node).click(); await this.settle(); }
}

module.exports = {Page, parse};
