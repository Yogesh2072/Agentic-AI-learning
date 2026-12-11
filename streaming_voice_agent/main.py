"""
Streaming voice agent: streaming STT -> streaming LLM -> streaming TTS.

    mic --(100 ms PCM chunks)--> OpenAI Realtime transcription (WebSocket + server VAD)
            -- So, instead of sending one 3-second audio file, your application sends approximately 30 smaller chunks.
        --(final transcript)--> chat completion with stream=True
        --(one sentence at a time)--> TTS with pcm streaming
        --(bytes as they arrive)--> one continuous speaker stream

Nothing waits for a previous stage to fully finish: the agent starts speaking
sentence 1 while the LLM is still writing sentence 2.

Run from the repo root:
    python -m streaming_voice_agent.main
    BARGE_IN=1 python -m streaming_voice_agent.main   # headphones only: lets you interrupt the agent


==========================================================================================
 BEGINNER PRIMER: threads vs asyncio (read this first!)
==========================================================================================

This program does several things "at the same time":
    - record from the mic
    - send audio to OpenAI and receive the transcript
    - ask the LLM for a reply
    - download TTS audio
    - play audio on the speaker

It uses TWO different tools to do that:

1) THREADS (real parallel workers)
   A thread is a separate worker running alongside your main program.
   The `sounddevice` library creates its OWN hidden threads for the mic and the
   speaker. Every ~100 ms, that hidden thread calls one of our functions
   (a "callback"):
        _on_mic()              -> called by the MIC thread with new recorded audio
        StreamingPlayer._callback() -> called by the SPEAKER thread asking "what do I play next?"
   We never start these threads ourselves; sounddevice does it.

   Rule: audio-thread callbacks must be FAST and must never wait
   (no `await`, no network calls). If they're slow, the audio stutters.

2) ASYNCIO (one thread, many tasks taking turns)
   Everything else (WebSocket, LLM, TTS) runs on the MAIN thread inside the
   asyncio "event loop". Each `async def` function is a coroutine, and when it hits
   `await` (e.g. waiting for the network) it pauses and lets another task run.
   So they "take turns" very quickly: no real parallelism, but nothing sits idle.

   Tasks running in the event loop in this program:
        _run_stt()          -> WebSocket: receives transcript events from OpenAI
        _send_mic()         -> WebSocket: sends mic audio to OpenAI
        _run_agent()        -> waits for finished user sentences, starts a reply
        _llm_to_sentences() -> streams the LLM reply, cuts it into sentences
        _tts_worker()       -> turns each sentence into audio bytes

HOW THE TWO WORLDS TALK TO EACH OTHER SAFELY
   When two threads touch the same data at the same moment, you get bugs
   ("race conditions"). So we use thread-safe tools:
        queue.Queue                      -> thread-safe "conveyor belt" (main thread -> speaker thread)
        threading.Lock                   -> "only one thread may enter this block at a time"
        threading.Event                  -> thread-safe True/False flag ("is the agent speaking?")
        loop.call_soon_threadsafe(...)   -> "dear event loop, please run this for me"
                                            (mic thread -> asyncio world)
   And inside the asyncio world (same thread) we use asyncio.Queue to pass data
   between tasks.

DATA FLOW, STEP BY STEP
   STEP 1  mic thread       : _on_mic() gets 100 ms of audio -> puts it in mic_q
   STEP 2  asyncio task     : _send_mic() takes it from mic_q -> sends to OpenAI over WebSocket
   STEP 3  asyncio task     : _run_stt() receives live transcript events -> _on_stt_event()
   STEP 4  _on_stt_event()  : when you stop talking, the final sentence goes into `turns`
   STEP 5  asyncio task     : _run_agent() takes it from `turns` -> starts _respond()
   STEP 6  asyncio task     : _llm_to_sentences() streams the LLM reply -> sentences queue
   STEP 7  asyncio task     : _tts_worker() turns each sentence into audio -> player.write()
   STEP 8  speaker thread   : StreamingPlayer._callback() plays the bytes
==========================================================================================
"""

import asyncio  # event loop + tasks (concurrency on ONE thread)
import base64  # turn raw audio bytes into text so they fit inside JSON
import json
import os
import queue  # thread-SAFE queue (used between the main thread and the speaker thread)
import re
import threading  # Lock and Event: tools for sharing data safely between threads
import time

import numpy as np  # fast math on audio samples (used for fade-in / fade-out)
import sounddevice as sd  # mic + speaker access (runs its own audio threads)
import websockets  # WebSocket client: a two-way, always-open connection to OpenAI
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()  # reads OPENAI_API_KEY from the .env file into environment variables

# ---------------------------------------------------------------- config
SAMPLE_RATE = 24000  # Realtime input and TTS "pcm" output are both 24 kHz mono int16
MIC_BLOCK = 2400  # 100 ms of audio per WebSocket message (24000 samples/sec * 0.1 sec)

STT_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
STT_MODEL = "gpt-4o-transcribe"
LLM_MODEL = "gpt-4.1-mini"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "coral"
TTS_INSTRUCTIONS = "Always speak in a cheerful manner, full of delight and happiness."

# On speakers the mic hears the agent and would transcribe its own voice, so by
# default the mic is muted (we send silence) while the agent talks.
# With headphones set BARGE_IN=1: mic stays open and speaking interrupts the agent.
BARGE_IN = os.getenv("BARGE_IN") == "1"
#BARGE_IN = True  # For testing, set to True to allow mic input while agent is speaking
ECHO_TAIL_SECONDS = 0.4  # keep the mic muted a bit after playback ends (speaker latency/echo)

SYSTEM_PROMPT = """
You're an expert voice agent. You are given the transcript of what the user
said using voice. Whatever you output is converted to audio and played back,
so reply in short, natural spoken sentences. No markdown, lists, emojis or code.
"""

# End of a sentence: . ! ? (optionally followed by a closing quote/bracket) + whitespace, or a newline
# Example: "Hi there! How are" -> finds the end of "Hi there! " so we can send that sentence to TTS now.
SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+|\n+")

# ---- anti-"burp" settings (smooth playback) ----
# FIX 1 - safety buffer: don't start (or resume) playing until this much audio is
# waiting. Then a small network hiccup is absorbed by the buffer instead of
# cutting a word in half. 250 ms * 24000 samples/sec * 2 bytes/sample = 12000 bytes.
PREBUFFER_BYTES = int(0.25 * SAMPLE_RATE) * 2
# FIX 3a - merge tiny sentences: TTS sounds odd on fragments like "Sure!" or "Oh!",
# so we glue sentences together until a chunk has at least this many characters.
MIN_TTS_CHARS = 40
# FIX 3b - fade each sentence in/out over 5 ms so clips join without a "click".
FADE_SAMPLES = int(0.005 * SAMPLE_RATE)  # 120 samples

client = AsyncOpenAI()  # async client: its calls are awaited, so they don't block other tasks


def fade(pcm: bytes, fade_in: bool, fade_out: bool) -> bytes:
    """Smoothly ramp the volume up at the start and/or down at the end of a PCM clip.

    A sound wave that suddenly jumps from 0 to loud (or loud to 0) is heard as a
    click. Multiplying the first/last few samples by 0 -> 1 (or 1 -> 0) removes it.
    """
    even = len(pcm) // 2 * 2  # int16 = 2 bytes per sample; a stray odd byte is kept as-is
    samples = np.frombuffer(pcm[:even], dtype=np.int16).astype(np.float32)
    n = min(FADE_SAMPLES, len(samples))
    if n == 0:
        return pcm
    if fade_in:
        samples[:n] *= np.linspace(0.0, 1.0, n)  # volume ramps 0% -> 100%
    if fade_out:
        samples[-n:] *= np.linspace(1.0, 0.0, n)  # volume ramps 100% -> 0%
    return samples.astype(np.int16).tobytes() + pcm[even:]


# ---------------------------------------------------------------- audio out
class StreamingPlayer:
    """One always-open speaker stream fed with raw PCM bytes.

    Playback starts once a small safety buffer (250 ms) has arrived, consecutive
    sentences play back-to-back without gaps, and clear() stops playback instantly (barge-in).

    THREADING PICTURE for this class:

        MAIN thread (asyncio)                     SPEAKER thread (owned by sounddevice)
        ---------------------                     -------------------------------------
        write(bytes) ---> [ self._chunks queue ] ---> _callback() fills the speaker buffer
        clear()  ------ uses self._lock --------- _callback() also uses self._lock

    Two threads touch `self._chunks` and `self._buf`, which is why we use a
    thread-safe queue.Queue and a threading.Lock.
    """

    def __init__(self):
        # queue.Queue (NOT asyncio.Queue) because a DIFFERENT thread (the speaker
        # thread) reads from it. queue.Queue is safe to use from multiple threads.
        self._chunks: queue.Queue[bytes] = queue.Queue()

        # Leftover bytes that were taken from the queue but not played yet
        # (the speaker asks for a fixed amount each time; chunks come in other sizes).
        self._buf = b""

        # A Lock is like a single key to a room: only the thread holding the key may
        # enter a `with self._lock:` block. The other thread waits at the door until
        # the key is returned. This stops clear() (main thread) and _callback()
        # (speaker thread) from changing self._buf at the same moment.
        self._lock = threading.Lock()

        # --- FIX 1: safety buffer state (all protected by self._lock) ---
        self._queued = 0  # how many bytes are waiting in self._chunks
        self._playing = False  # False = "filling the safety buffer", True = "playing"
        self._eos = False  # "end of stream": the whole reply has been written, play the rest
        # --- glitch counters (written by the speaker thread, read by the main thread) ---
        self.underflows = 0  # the sound card missed a deadline (FIX 2 should stop these)
        self.dry_outs = 0  # we ran out of audio in the middle of a reply (FIX 1 handles these)

        # Open the speaker. From now on sounddevice's SPEAKER THREAD calls
        # self._callback about every few milliseconds asking for audio to play.
        # FIX 2: latency="high" asks macOS for a bigger hardware buffer (~50-100 ms more
        # delay, which you won't notice). With the default "low", a tiny pause in
        # Python can make the sound card miss its deadline -> crackle/burp.
        self._stream = sd.RawOutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            latency="high", callback=self._callback,
        )
        self._stream.start()  # speaker thread starts here (it plays silence until we write audio)

    def write(self, data: bytes):
        # Called from the MAIN thread (by _tts_worker). Drop the bytes on the
        # conveyor belt; the speaker thread picks them up on its own.
        with self._lock:  # _queued/_eos are shared with the speaker thread
            self._chunks.put(data)
            self._queued += len(data)
            self._eos = False  # more audio is coming for this reply

    def finish(self):
        # Called from the MAIN thread once the whole reply has been written.
        # Tells the speaker thread: "no more audio is coming, play what's left even if
        # it's less than the safety buffer" (otherwise a short last bit would wait forever).
        with self._lock:
            self._eos = True

    def clear(self):
        # Called from the MAIN thread when the user interrupts (barge-in) or on an error.
        # Take the lock so the speaker thread can't be halfway through reading _buf.
        with self._lock:
            self._buf = b""  # throw away leftover bytes
            while not self._chunks.empty():  # throw away everything still queued
                self._chunks.get_nowait()
            self._queued = 0
            self._playing = False

    def busy(self) -> bool:
        # True while there is still audio waiting to be played.
        return bool(self._buf) or self._queued > 0

    async def drain(self):
        # Wait (without blocking other asyncio tasks) until everything has been played.
        while self.busy():
            await asyncio.sleep(0.05)  # pause 50 ms, letting other tasks run meanwhile

    def close(self):
        self._stream.stop()  # stops the speaker thread
        self._stream.close()

    def _callback(self, outdata, frames, _time, _status):  # runs on the audio thread
        # ⚠️ This runs on the SPEAKER THREAD, not the main thread.
        # sounddevice says: "fill `outdata` with `frames` audio frames, quickly!"
        # It must be fast and never wait, or you'll hear crackles.
        need = frames * 2  # int16 mono = 2 bytes per frame

        if _status.output_underflow:  # sounddevice tells us the sound card missed a deadline
            self.underflows += 1

        with self._lock:  # take the key: write()/clear() can't run while we're in here
            available = len(self._buf) + self._queued

            # FIX 1: while filling the safety buffer, play silence and keep waiting until
            # there's enough audio stored up (or the reply is complete and this is all of it).
            if not self._playing:
                if available >= PREBUFFER_BYTES or (self._eos and available > 0):
                    self._playing = True  # buffer is full enough -> start playing
                else:
                    outdata[:] = b"\x00" * need
                    return

            # Pull chunks off the queue until we have enough bytes (or the queue is empty).
            while len(self._buf) < need:
                try:
                    # get_nowait() = "give me an item, but DON'T wait if there is none"
                    data = self._chunks.get_nowait()
                except queue.Empty:
                    break  # nothing more to play right now
                self._buf += data
                self._queued -= len(data)
            # Take exactly what the speaker needs; keep the rest for next time.
            chunk, self._buf = self._buf[:need], self._buf[need:]

            if len(chunk) < need:
                # We ran out of audio. Go back to "filling the safety buffer" mode, so
                # playback resumes only once 250 ms is stored up again: you hear one clean
                # pause instead of many tiny choppy gaps (the "burp").
                self._playing = False
                if not self._eos:  # if the reply is done, running out is normal, not a glitch
                    self.dry_outs += 1
        # (lock released here)

        outdata[: len(chunk)] = chunk  # play the audio we have
        outdata[len(chunk):] = b"\x00" * (need - len(chunk))  # silence when nothing queued


# ---------------------------------------------------------------- agent
class StreamingVoiceAgent:
    def __init__(self):
        # Conversation history sent to the LLM every turn (so it remembers context).
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Creating the player opens the speaker (starts the SPEAKER thread).
        self.player = StreamingPlayer()

        # threading.Event = a thread-safe True/False flag.
        #   .set()    -> True   (agent started speaking)
        #   .clear()  -> False  (agent finished)
        #   .is_set() -> read it
        # It's a threading.Event (not a plain bool) because the MIC thread reads it
        # while the MAIN thread changes it.
        self.speaking = threading.Event()  # read from the mic thread

        # asyncio.Queue = a queue for passing data between asyncio TASKS (same thread).
        # mic_q : mic audio chunks waiting to be sent to OpenAI   (STEP 1 -> STEP 2)
        # turns : finished user sentences waiting for an answer   (STEP 4 -> STEP 5)
        self.mic_q: asyncio.Queue[bytes] = asyncio.Queue()
        self.turns: asyncio.Queue[str] = asyncio.Queue()

        # The reply task currently running (kept so we can cancel it on barge-in).
        self.current: asyncio.Task | None = None

        self._live_line = False  # are we mid-way through printing a live transcript?
        self._t_user = 0.0  # when the user finished speaking (for the latency print)
        self._first_audio = False  # has the first audio chunk of this reply arrived yet?

    async def run(self):
        # asyncio.get_running_loop() is a function that returns the currently running event loop in an asynchronous context.
        # It allows you to access the event loop that is managing the execution of asynchronous tasks and coroutines in your program.
        # We save it because the MIC thread needs it later to hand audio over to
        # the asyncio world (see _on_mic -> call_soon_threadsafe).
        self.loop = asyncio.get_running_loop()
        #RawInputStream is a class provided by the sounddevice library that allows you to capture raw audio input from a microphone or other audio input device.
        mic = sd.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            #callback=self._on_mic is a parameter that specifies the callback function to be called whenever new audio data is available from the microphone.
            # blocksize=MIC_BLOCK -> call _on_mic every 2400 samples = every 100 ms.
            blocksize=MIC_BLOCK, callback=self._on_mic,
        )
        try:
            with mic:  # opening the mic starts the MIC thread; it calls _on_mic every 100 ms
                # TaskGroup runs both tasks at the same time (taking turns on the event loop)
                # and keeps waiting until both finish. If one crashes, the other is
                # cancelled too, so the program never half-runs.
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(self._run_stt())  # STEPS 2-4: listening / transcribing
                    tg.create_task(self._run_agent())  # STEPS 5-7: thinking / speaking
        finally:
            self.player.close()  # always close the speaker, even after Ctrl+C or an error

    # ---------- STEP 1: microphone (runs on the MIC THREAD)
    def _on_mic(self, indata, _frames, _time, _status):  # runs on the audio thread
        # ⚠️ Called by sounddevice's MIC THREAD every 100 ms with fresh audio.
        # Keep it tiny and fast; never await or do network calls here.
        data = bytes(indata)  # copy: sounddevice reuses `indata`'s memory after we return
        if self.speaking.is_set() and not BARGE_IN:
            data = bytes(len(data))  # send silence so the agent doesn't transcribe itself
        # Why call_soon_threadsafe? We're on the MIC thread, but mic_q belongs to the
        # asyncio event loop on the MAIN thread. asyncio objects are NOT thread-safe,
        # so we can't touch mic_q directly from here. Instead we ask the loop:
        # "when you get a moment, please run mic_q.put_nowait(data) on your own thread."
        self.loop.call_soon_threadsafe(self.mic_q.put_nowait, data)

    # ---------- STEP 2: send mic audio to OpenAI via WebSocket (asyncio task)
    async def _send_mic(self, ws):
        while True:
            # Wait until the mic thread has delivered a chunk. While waiting, `await`
            # lets other tasks (receiving transcripts, LLM, TTS) run.
            chunk = await self.mic_q.get()
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                # here we base64-encode the raw PCM bytes to send them as a JSON string over the WebSocket connection.
                "audio": base64.b64encode(chunk).decode(),
            }))

    # ---------- STEP 3: receive live transcription from OpenAI (asyncio task)
    async def _run_stt(self):
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        # websockets.connect() is a function that establishes a WebSocket connection to a specified URL.
        # It returns a WebSocket client object that can be used to send and receive messages over the WebSocket protocol.
        # The additional_headers parameter allows you to include custom headers in the WebSocket handshake
        async with websockets.connect(STT_URL, additional_headers=headers) as ws:
            # ws.send() is a coroutine that sends a message over the WebSocket connection.
            # It takes a single argument, which is the message to be sent. In this case, the message is a JSON-encoded string that contains information about the session update, including the type of session (transcription), audio input format, transcription model, language, turn detection settings, and noise reduction settings.
            # The message is sent to the server to initiate the transcription session and configure the audio input parameters.
            #   server_vad = "Voice Activity Detection" done by OpenAI: it detects when you
            #   start and stop talking. 600 ms of silence = "you finished your sentence".
            await ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {"input": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "transcription": {"model": STT_MODEL, "language": "en"},
                        "turn_detection": {"type": "server_vad", "silence_duration_ms": 600},
                        "noise_reduction": {"type": "near_field"},
                    }},
                },
            }))
            #BARGE_IN is a boolean variable that determines whether the microphone should remain open while the agent is speaking.
            #If BARGE_IN is set to True, the microphone will stay open, allowing the user to interrupt the agent's speech. If BARGE_IN is set to False, the microphone will be muted while the agent is speaking, preventing any interruptions.
            mode = "barge-in ON (use headphones)" if BARGE_IN else "mic muted while agent speaks"
            print(f"🎤 Listening... speak any time. [{mode}]  Ctrl+C to quit.\n")

            # Start STEP 2 as a separate task: SENDING audio and RECEIVING events
            # happen at the same time over the same WebSocket.
            sender = asyncio.create_task(self._send_mic(ws))
            try:
                # Receive loop: each message from OpenAI is one JSON "event".
                # `async for` waits for the next message without blocking other tasks.
                #This continuously listens for incoming WebSocket messages.
                async for raw in ws:
                    #raw contains one incoming WebSocket message.
                    self._on_stt_event(json.loads(raw))
            finally:
                sender.cancel()  # connection closed -> stop the sender task too

    # ---------- STEP 4: react to each transcription event
    def _on_stt_event(self, event: dict):
        kind = event["type"]
        if kind == "input_audio_buffer.speech_started":
            # OpenAI heard you start talking. If the agent is talking and barge-in is
            # enabled, stop the agent so you can speak.
            if BARGE_IN and self.speaking.is_set():
                self._interrupt()
        elif kind == "conversation.item.input_audio_transcription.delta":
            # A few new words of what you're saying ("delta" = the new part only).
            if not self._live_line:
                print("You: ", end="", flush=True)
                self._live_line = True
            print(event.get("delta") or "", end="", flush=True)  # live partial transcript
        elif kind == "conversation.item.input_audio_transcription.completed":
            # You stopped talking: this is the full, final sentence.
            text = event["transcript"].strip()
            if not self._live_line and text:
                print(f"You: {text}", end="")
            if self._live_line or text:
                print()
            self._live_line = False
            if text:
                # Hand the sentence to _run_agent (STEP 5). put_nowait never waits,
                # which is fine because this queue has no size limit.
                self.turns.put_nowait(text)
        elif kind == "error":
            print(f"\n[STT error] {event.get('error')}")

    def _interrupt(self):
        # Barge-in: stop the current reply immediately.
        if self.current and not self.current.done():
            # .cancel() makes the task stop at its next `await`
            # (it raises asyncio.CancelledError inside _respond).
            self.current.cancel()
        self.player.clear()  # drop audio not yet played -> the speaker goes silent at once
        print("\n[interrupted]")

    # ---------- STEP 5: wait for a user sentence, then reply (asyncio task)
    async def _run_agent(self):
        while True:
            text = await self.turns.get()  # sleep here until you say something
            # Run the reply as its own task so _interrupt() can cancel it.
            self.current = asyncio.create_task(self._respond(text))
            await asyncio.wait({self.current})  # doesn't raise if the task was cancelled

    async def _respond(self, user_text: str):
        self.messages.append({"role": "user", "content": user_text})
        self.speaking.set()  # flag = True -> the mic thread now sends silence (if no barge-in)
        self._t_user = time.perf_counter()
        self._first_audio = False

        # asyncio.Queue connecting STEP 6 (producer) to STEP 7 (consumer).
        # `None` in this queue means "no more sentences".
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        reply_parts: list[str] = []
        try:
            # LLM writes sentences into the queue while TTS reads them out concurrently.
            # Producer/consumer pattern:
            #     _llm_to_sentences --put--> [sentences] --get--> _tts_worker
            # Both run at the same time, so speech starts after the FIRST sentence,
            # not after the whole reply.
            #async with asyncio.TaskGroup() as tg: is used to run multiple asynchronous tasks concurrently and manage them together.
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._llm_to_sentences(sentences, reply_parts))
                tg.create_task(self._tts_worker(sentences))
            # Both tasks are done here: all audio is downloaded, maybe not played yet.
            self.player.finish()  # "that's everything": play the tail even if < safety buffer
            await self.player.drain()  # wait until the speaker has played everything
            await asyncio.sleep(ECHO_TAIL_SECONDS)  # let the speaker echo die out
            self._report_glitches()
        except Exception as e:  # API/network errors; CancelledError (barge-in) passes through
            self.player.clear()  # don't leave half a reply in the speaker queue
            print(f"\n[agent error] {e!r}")
        finally:
            # `finally` runs whether we finished normally, failed, or were cancelled.
            reply = "".join(reply_parts).strip()
            if reply:  # keep even a partial (interrupted) reply so the conversation has context
                self.messages.append({"role": "assistant", "content": reply})
            self.speaking.clear()  # flag = False -> the mic thread sends real audio again

    def _report_glitches(self):
        # The speaker thread only increments counters (printing there could itself cause
        # glitches); we print them here on the main thread, once per reply, then reset.
        p = self.player
        if p.underflows or p.dry_outs:
            print(f"   ⚠️  audio glitches this reply: {p.underflows} sound-card underflows, "
                  f"{p.dry_outs} times the buffer ran dry (network slower than playback)")
        p.underflows = p.dry_outs = 0

    # ---------- STEP 6: stream the LLM reply and cut it into sentences (producer)
    async def _llm_to_sentences(self, out: asyncio.Queue, reply_parts: list[str]):
        # stream=True -> the reply arrives in small pieces (a few characters each)
        # instead of all at once at the end.
        stream = await client.chat.completions.create(
            model=LLM_MODEL, messages=self.messages, stream=True
        )
        print("AI: ", end="", flush=True)
        #print("Yogesh",self.messages )
        buffer = ""  # text received but not yet a complete sentence
        pending = ""  # FIX 3a: complete sentences held back until they're long enough for TTS
        async for chunk in stream:  # each loop = one new small piece of text
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue
            print(delta, end="", flush=True)
            #reply
            reply_parts.append(delta)
            buffer += delta
            # cut every finished sentence out of the buffer
            # e.g. buffer = "Sure! I can he" -> sentence "Sure!", keep "I can he"
            while m := SENTENCE_END.search(buffer):
                sentence, buffer = buffer[: m.end()].strip(), buffer[m.end():]
                pending = f"{pending} {sentence}".strip()
                # FIX 3a: only send to TTS once the chunk is long enough, so a tiny
                # fragment like "Sure!" is spoken together with the next sentence.
                if len(pending) >= MIN_TTS_CHARS:
                    await out.put(pending)  # STEP 7 can start speaking this now
                    pending = ""
        print()
        rest = f"{pending} {buffer}".strip()  # held-back sentences + unfinished last sentence
        if rest:
            await out.put(rest)
        await out.put(None)  # done

    # ---------- STEP 7: turn each sentence into audio (consumer)
    async def _tts_worker(self, sentences: asyncio.Queue):
        # Sentences are fetched one after another, but playback runs independently on the
        # speaker stream, so sentence N+1 downloads while sentence N is still playing.
        # `:=` (walrus) assigns and checks in one line: loop until we get None ("done").
        while (sentence := await sentences.get()) is not None:
            # with_streaming_response -> audio bytes arrive bit by bit instead of all at the end
            async with client.audio.speech.with_streaming_response.create(
                model=TTS_MODEL,
                voice=TTS_VOICE,
                instructions=TTS_INSTRUCTIONS,
                input=sentence,
                response_format="pcm",  # raw 24 kHz int16 audio: can be played directly, no decoding
            ) as resp:
                # FIX 3b: to fade out the END of the sentence we must know which chunk is
                # the last one, but we only find that out when the stream ends. So we
                # always hold back one chunk (`held`) and write it when the next arrives.
                held: bytes | None = None
                is_first_chunk = True
                async for audio in resp.iter_bytes(chunk_size=4096):
                    if not self._first_audio:
                        self._first_audio = True
                        print(f"   ⏱  first audio {time.perf_counter() - self._t_user:.2f}s after you stopped")
                    if held is not None:
                        # STEP 8 happens on the SPEAKER THREAD: write() just puts the bytes
                        # on the conveyor belt and returns immediately.
                        #write here means "send these audio bytes to the speaker for playback".
                        self.player.write(fade(held, fade_in=True, fade_out=False) if is_first_chunk else held)
                        is_first_chunk = False
                    held = audio
                if held is not None:  # the last chunk of this sentence: fade it out
                    self.player.write(fade(held, fade_in=is_first_chunk, fade_out=True))


def main():
    try:
        # asyncio.run() creates the event loop on the MAIN thread, runs run() inside it,
        # and closes the loop at the end.
        asyncio.run(StreamingVoiceAgent().run())
    except KeyboardInterrupt:  # Ctrl+C
        print("\nKeep coming ma boy !")


if __name__ == "__main__":
    main()
