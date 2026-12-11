// AudioWorklets run on the browser's AUDIO THREAD (like sounddevice's callbacks
// in main.py). process() is called every 128 samples (~5 ms) and must be fast.
// They talk to app.js (main thread) only through `this.port.postMessage`.

const MIC_CHUNK = 2400; // 100 ms at 24 kHz, same as MIC_BLOCK in main.py
const PREBUFFER = 6000; // 250 ms safety buffer, same idea as PREBUFFER_BYTES in main.py

// ---- Microphone: float samples -> 16-bit PCM chunks of 100 ms -> app.js -> server
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Int16Array(MIC_CHUNK);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0][0]; // first input, first channel (mono)
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        const s = Math.max(-1, Math.min(1, ch[i])); // browser gives floats -1..1
        this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff; // -> int16
        if (this.n === MIC_CHUNK) {
          // transfer the buffer (no copy) and start a new one
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Int16Array(MIC_CHUNK);
          this.n = 0;
        }
      }
    }
    return true; // keep running
  }
}

// ---- Speaker: same logic as StreamingPlayer in main.py
//   - queue of audio chunks
//   - 250 ms safety buffer before starting / after running dry
//   - "eos" = whole reply received, play the tail even if it's short
//   - "clear" = stop immediately (interrupt)
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; // Float32Array chunks
    this.queued = 0; // samples waiting
    this.offset = 0; // read position inside queue[0]
    this.playing = false;
    this.eos = false;
    this.reported = true; // have we already told app.js "drained"?

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (msg.type === "audio") {
        const pcm = new Int16Array(msg.buf);
        const f = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
        this.queue.push(f);
        this.queued += f.length;
        this.eos = false;
        this.reported = false;
      } else if (msg.type === "eos") {
        this.eos = true;
        this.reported = false;
      } else if (msg.type === "clear") {
        this.queue = [];
        this.queued = 0;
        this.offset = 0;
        this.playing = false;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0]; // starts as silence (zeros)

    if (!this.playing) {
      if (this.queued >= PREBUFFER || (this.eos && this.queued > 0)) {
        this.playing = true; // safety buffer full -> start
      } else {
        this.checkDrained();
        return true; // keep playing silence
      }
    }

    let i = 0;
    while (i < out.length && this.queue.length) {
      const chunk = this.queue[0];
      const take = Math.min(out.length - i, chunk.length - this.offset);
      out.set(chunk.subarray(this.offset, this.offset + take), i);
      i += take;
      this.offset += take;
      this.queued -= take;
      if (this.offset >= chunk.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    if (i < out.length) this.playing = false; // ran dry -> refill safety buffer first

    this.checkDrained();
    return true;
  }

  checkDrained() {
    // Reply fully received AND fully played -> tell app.js (which tells the server).
    if (this.eos && this.queued === 0 && !this.reported) {
      this.reported = true;
      this.port.postMessage("drained");
    }
  }
}

registerProcessor("mic-processor", MicProcessor);
registerProcessor("player-processor", PlayerProcessor);
