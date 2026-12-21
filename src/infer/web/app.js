"use strict";
const el = id => document.getElementById(id);
let socket = null, running = false, busy = false, timer = 0, elapsedTimer = 0, started = 0;
let activeInput = "", activeChunk = null, nextIndex = 1, nextChunkNumber = 1;
const pending = [];
let identitiesReady = false;
fetch("/identities").then(response => {
  if (!response.ok) throw new Error("Unable to load identities");
  return response.json();
}).then(identities => {
  el("listen-prompt").value = identities.listen_prompt;
  el("talk-prompt").value = identities.talk_prompt;
  identitiesReady = true;
  controls();
}).catch(() => {
  el("status").textContent = "无法加载默认身份，请刷新页面重试";
});
controls();

function controls() {
  el("run").textContent = running ? "暂停" : socket ? "继续" : "开始推理";
  el("run").disabled = !identitiesReady || Boolean(socket && socket.readyState === WebSocket.CONNECTING);
  el("listen-prompt").disabled = !identitiesReady || Boolean(socket);
  el("talk-prompt").disabled = !identitiesReady || Boolean(socket);
  el("reset").disabled = running || busy;
  const elapsed = busy ? Math.floor((performance.now() - started) / 1000) : 0;
  const current = busy ? ` · 正在处理第 ${nextIndex} 片（${elapsed} 秒）` : "";
  el("queue").textContent = `待输入 ${pending.length} 片${current}`;
}

function step() {
  if (!running || busy || socket?.readyState !== WebSocket.OPEN) return;
  busy = true;
  started = performance.now();
  activeInput = pending.shift() ?? "";
  activeChunk = createChunk(activeInput);
  socket.send(activeInput);
  el("status").textContent = `正在生成第 ${nextIndex} 片`;
  controls();
  elapsedTimer = window.setInterval(controls, 1000);
}

function followTimeline() {
  el("timeline").scrollLeft = el("timeline").scrollWidth;
}

function createChunk(listen) {
  const chunk = document.createElement("div");
  chunk.className = "timeline-chunk active";
  chunk.dataset.index = String(nextChunkNumber);
  chunk.title = `第 ${nextChunkNumber} 片 · 生成中`;
  nextChunkNumber += 1;
  for (const [id, content] of [["listen", listen], ["talk", ""]]) {
    const text = document.createElement("span");
    text.className = `chunk-text ${id}`;
    text.dataset.lane = id;
    text.textContent = content + " ";
    text.setAttribute("aria-label", `${id === "listen" ? "人的输入" : "AI 输出"} ${content || "静默"}`);
    chunk.append(text);
  }
  el("timeline-content").append(chunk);
  followTimeline();
  return chunk;
}

function updateChunk(slice) {
  if (!activeChunk) return;
  activeChunk.classList.remove("active");
  activeChunk.classList.add(slice.state);
  const state = {
    silent: "静默", speaking: slice.listen ? "同时发言" : "发言", invalid: "结构异常"
  }[slice.state];
  activeChunk.title = `第 ${activeChunk.dataset.index} 片 · ${state} · ${slice.elapsed_ms} ms · 前缀 ${slice.prefix_tokens} token`;
  for (const [id, content] of [["listen", slice.listen], ["talk", slice.talk]]) {
    const text = activeChunk.querySelector(`[data-lane="${id}"]`);
    text.textContent = content + " ";
    text.setAttribute("aria-label", `${id === "listen" ? "人的输入" : "AI 输出"} ${content || "静默"}`);
  }
  el("slice-info").textContent = activeChunk.title;
  el("slice-tokens").textContent = slice.ids.join(" ");
  followTimeline();
}

el("run").onclick = () => {
  if (!identitiesReady) return;
  running = !running;
  clearTimeout(timer);
  if (!running) {
    el("status").textContent = busy ? `第 ${nextIndex} 片生成完成后暂停` : "已暂停";
  } else if (socket) {
    step();
  } else {
    el("status").textContent = "正在连接推理服务";
    const params = new URLSearchParams({
      listen_prompt: el("listen-prompt").value,
      talk_prompt: el("talk-prompt").value
    });
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/session?" + params);
    socket = ws;
    busy = false;
    ws.onopen = () => {
      el("status").textContent = "已连接，正在初始化会话";
    };
    ws.onmessage = event => {
      const response = JSON.parse(event.data);
      if (response.started) {
        el("status").textContent = `第 ${nextIndex} 片已送达服务端，正在整理输入`;
        return;
      }
      if (response.generating) {
        el("status").textContent = `模型开始生成，第 ${nextIndex} 片上下文 ${response.generating} token`;
        return;
      }
      if (response.partial) {
        if (activeChunk) {
          const talk = activeChunk.querySelector('[data-lane="talk"]');
          talk.textContent = talk.textContent.slice(0, -1) + response.partial + " ";
          talk.setAttribute("aria-label", `AI 输出 ${talk.textContent.trimEnd()}`);
          followTimeline();
        }
        el("status").textContent = `第 ${nextIndex} 片已收到模型文本（${Math.floor((performance.now() - started) / 1000)} 秒）`;
        return;
      }
      clearInterval(elapsedTimer);
      if (response.ready) {
        busy = false;
        nextIndex = 1;
        controls();
        if (running) timer = setTimeout(step, 0);
        return;
      }
      const slice = response.slice;
      updateChunk(slice);
      nextIndex = slice.index + 1;
      busy = false;
      activeInput = "";
      activeChunk = null;
      el("status").textContent = slice.state === "silent"
        ? `第 ${slice.index} 片已完成，模型静默（${slice.elapsed_ms} ms）`
        : `第 ${slice.index} 片已完成（${slice.elapsed_ms} ms）`;
      controls();
      if (running) timer = setTimeout(step, Math.max(0, 320 - (performance.now() - started)));
    };
    ws.onerror = () => {
      el("status").textContent = "WebSocket 连接错误，请查看服务端日志后重试";
    };
    ws.onclose = event => {
      if (socket !== ws) return;
      clearTimeout(timer);
      clearInterval(elapsedTimer);
      socket = null;
      if (busy && activeInput) pending.unshift(activeInput);
      if (busy && activeChunk) {
        activeChunk.classList.remove("active");
        activeChunk.classList.add("interrupted");
        activeChunk.title = `第 ${activeChunk.dataset.index} 片 · 连接中断`;
      }
      running = busy = false;
      activeInput = "";
      activeChunk = null;
      const reason = event.reason || (event.code === 1000 ? "正常关闭" : `连接码 ${event.code}`);
      el("status").textContent = event.code === 1013
        ? "另一个推理会话正在使用模型。关闭其他 demo 页面后可重试。"
        : `连接已结束：${reason}。待输入内容仍保留，可重试或重置。`;
      controls();
    };
  }
  controls();
};

el("reset").onclick = () => {
  const previous = socket;
  socket = null;
  previous?.close();
  clearTimeout(timer);
  clearInterval(elapsedTimer);
  pending.length = 0;
  activeInput = "";
  activeChunk = null;
  nextIndex = 1;
  nextChunkNumber = 1;
  running = busy = false;
  el("timeline-content").replaceChildren();
  el("slice-info").textContent = "";
  el("slice-tokens").textContent = "";
  el("run").disabled = false;
  el("status").textContent = "就绪";
  controls();
};

document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  const input = el("message");
  if (!input.value.trim()) return;
  const pieces = Array.from(new Intl.Segmenter("zh", {granularity:"word"}).segment(input.value), item => item.segment);
  if (pending.length + pieces.length > 1024) {
    el("status").textContent = "输入队列已满，请等待模型推进";
    return;
  }
  pending.push(...pieces);
  input.value = "";
  controls();
  if (!socket && !running) {
    el("run").click();
  } else if (running && !busy && socket?.readyState === WebSocket.OPEN) {
    step();
  } else if (!running) {
    el("status").textContent = "已加入队列，点击继续推理";
  }
};
