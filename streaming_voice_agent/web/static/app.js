// Main-thread browser code: UI + WebSocket + wiring the audio worklets.

const SAMPLE_RATE = 24000; // must match the server (PCM16, 24 kHz, mono)

const $ = (id) => document.getElementById(id);
const chat = $("chat");
const statusEl = $("status");
const startBtn = $("start");
const stopSpeakingBtn = $("stopSpeaking");
const bargeIn = $("bargeIn");
const form = $("form");
const input = $("input");

let ws = null;
let ctx = null; // AudioContext
let micStream = null;
let player = null; // AudioWorkletNode for the speaker
let userBubble = null; // live "You" bubble being transcribed
let aiBubble = null; // "AI" bubble being written

// ---------------------------------------------------------------- UI helpers
function setStatus(state, text) {
  statusEl.dataset.state = state; // idle | listening | thinking | speaking
  statusEl.querySelector(".label").textContent = text;
}

function addBubble(role, text = "") {
  const empty = chat.querySelector(".empty");
  if (empty) empty.remove();
  const row = document.createElement("div");
  row.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.appendChild(bubble);
  chat.appendChild(row);
  scrollDown();
  return bubble;
}

function addMeta(bubble, text) {
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = text;
  bubble.parentElement.appendChild(meta);
}

function scrollDown() {
  chat.scrollTop = chat.scrollHeight;
}

function setConnected(on) {
  startBtn.textContent = on ? "End conversation" : "Start conversation";
  startBtn.classList.toggle("danger", on);
  input.disabled = !on;
  form.querySelector("button").disabled = !on;
  bargeIn.disabled = !on;
  if (!on) {
    stopSpeakingBtn.disabled = true;
    setStatus("idle", "Not connected");
  }
}

// ---------------------------------------------------------------- start / stop
async function start() {
  startBtn.disabled = true;
  try {
    // 1) Audio: one AudioContext at 24 kHz for both mic and speaker.
    ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
    await ctx.audioWorklet.addModule("/static/worklets.js");

    // 2) Microphone (browser asks for permission here).
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const micSource = ctx.createMediaStreamSource(micStream);
    const mic = new AudioWorkletNode(ctx, "mic-processor", { numberOfOutputs: 0 });
    micSource.connect(mic);

    // 3) Speaker.
    player = new AudioWorkletNode(ctx, "player-processor", { outputChannelCount: [1] });
    player.connect(ctx.destination);
    player.port.onmessage = (e) => {
      if (e.data === "drained") send({ type: "playback_done" });
    };

    // 4) WebSocket to our server.
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      setConnected(true);
      send({ type: "config", barge_in: bargeIn.checked });
      setStatus("thinking", "Connecting…");
    };
    ws.onmessage = onServerMessage;
    ws.onclose = () => stop();
    ws.onerror = () => addBubble("system", "Connection error. Is the server running?");

    // mic chunks -> server (binary)
    mic.port.onmessage = (e) => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
    };
  } catch (err) {
    addBubble("system", `Could not start: ${err.message}`);
    stop();
  } finally {
    startBtn.disabled = false;
  }
}

function stop() {
  if (ws) {
    ws.onclose = null;
    ws.close();
    ws = null;
  }
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  micStream = null;
  if (ctx) ctx.close();
  ctx = null;
  player = null;
  userBubble = aiBubble = null;
  setConnected(false);
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// ---------------------------------------------------------------- server events
function onServerMessage(e) {
  // Binary = TTS audio -> speaker worklet
  if (e.data instanceof ArrayBuffer) {
    player?.port.postMessage({ type: "audio", buf: e.data }, [e.data]);
    return;
  }

  const msg = JSON.parse(e.data);
  switch (msg.type) {
    case "ready":
      setStatus("listening", "Listening… speak any time");
      break;

    case "user_partial": // live words while you talk
      if (!userBubble) userBubble = addBubble("user");
      userBubble.textContent += msg.text;
      userBubble.classList.add("live");
      scrollDown();
      break;

    case "user_final": // you stopped talking
      if (msg.text) {
        if (!userBubble) userBubble = addBubble("user");
        userBubble.textContent = msg.text;
        userBubble.classList.remove("live");
      } else if (userBubble) {
        userBubble.parentElement.remove(); // only noise was heard
      }
      userBubble = null;
      break;

    case "ai_start":
      aiBubble = addBubble("ai");
      aiBubble.classList.add("live");
      setStatus("thinking", "Thinking…");
      stopSpeakingBtn.disabled = false;
      break;

    case "ai_delta":
      if (aiBubble) {
        aiBubble.textContent += msg.text;
        scrollDown();
      }
      break;

    case "latency":
      setStatus("speaking", "Speaking…");
      if (aiBubble) addMeta(aiBubble, `first audio in ${msg.seconds}s`);
      break;

    case "ai_audio_done": // all audio sent; play the tail, then report "drained"
      player?.port.postMessage({ type: "eos" });
      break;

    case "clear_audio": // interrupted
      player?.port.postMessage({ type: "clear" });
      if (aiBubble) addMeta(aiBubble, "interrupted");
      break;

    case "ai_end":
      aiBubble?.classList.remove("live");
      aiBubble = null;
      stopSpeakingBtn.disabled = true;
      setStatus("listening", "Listening… speak any time");
      break;

    case "error":
      addBubble("system", `Error: ${msg.message}`);
      break;
  }
}

// ---------------------------------------------------------------- controls
startBtn.addEventListener("click", () => (ws ? stop() : start()));

stopSpeakingBtn.addEventListener("click", () => send({ type: "interrupt" }));

bargeIn.addEventListener("change", () => send({ type: "config", barge_in: bargeIn.checked }));

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  addBubble("user", text);
  send({ type: "text", text });
  input.value = "";
});

setConnected(false);
