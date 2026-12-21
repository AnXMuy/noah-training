"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor() {
    this.value = "";
    this.textContent = "";
    this.dataset = {};
    this.children = [];
    this.disabled = false;
    this.classList = {add() {}, remove() {}};
  }
  append(element) { this.children.push(element); }
  replaceChildren() { this.children = []; }
  setAttribute() {}
  querySelector(selector) {
    return this.children.find(child => selector.includes(child.dataset.lane));
  }
  click() { this.onclick(); }
}

async function main() {
  const elements = new Map();
  const form = new Element();
  const connections = [];
  const getElement = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  class Socket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor(url) {
      this.url = new URL(url);
      this.readyState = Socket.CONNECTING;
      this.sent = [];
      connections.push(this);
    }
    send(text) { this.sent.push(text); }
    close() { this.readyState = 3; }
  }
  const context = {
    document: {
      getElementById: getElement,
      querySelector: () => form,
      createElement: () => new Element()
    },
    WebSocket: Socket,
    location: {protocol: "http:", host: "127.0.0.1:8080"},
    URLSearchParams,
    Intl,
    performance: {now: () => 0},
    setTimeout: () => 1,
    clearTimeout() {},
    clearInterval() {},
    window: {setInterval: () => 1},
    fetch: async () => ({ok: true, json: async () => ({
      listen_prompt: "Default user", talk_prompt: "Default assistant"
    })})
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "app.js"), "utf8"), context);
  assert.equal(getElement("run").disabled, true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(getElement("listen-prompt").value, "Default user");
  assert.equal(getElement("talk-prompt").value, "Default assistant");
  assert.equal(getElement("run").disabled, false);
  getElement("listen-prompt").value = "";
  getElement("talk-prompt").value = "你是书店老板 & 导购";
  getElement("message").value = "你好";
  form.onsubmit({preventDefault() {}});
  const socket = connections[0];
  assert.equal(socket.url.searchParams.get("listen_prompt"), "");
  assert.equal(socket.url.searchParams.get("talk_prompt"), "你是书店老板 & 导购");
  assert.equal(getElement("listen-prompt").disabled, true);
  assert.equal(getElement("talk-prompt").disabled, true);
  socket.readyState = Socket.OPEN;
  socket.onmessage({data: JSON.stringify({ready: true})});
  context.step();
  assert.equal(socket.sent[0], "你好");
  socket.onmessage({data: JSON.stringify({slice: {
    index: 1, listen: "你好", talk: "欢迎", state: "speaking",
    elapsed_ms: 10, prefix_tokens: 32, ids: [1, 2]
  }})});
  assert.equal(getElement("timeline-content").children.length, 1);
  getElement("run").click();
  getElement("reset").click();
  assert.equal(getElement("listen-prompt").disabled, false);
  assert.equal(getElement("talk-prompt").disabled, false);
  assert.equal(getElement("timeline-content").children.length, 0);
  getElement("talk-prompt").value = "新身份";
  getElement("run").click();
  assert.equal(connections[1].url.searchParams.get("talk_prompt"), "新身份");
  console.log("Demo identity defaults, URL encoding, input protocol, locking, reset, and reconnect passed.");
}

main().catch(error => { console.error(error); process.exitCode = 1; });
