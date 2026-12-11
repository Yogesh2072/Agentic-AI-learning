"""
Web version of the streaming voice agent.

The BROWSER does the mic + speaker + chat UI. This SERVER sits in the middle:

    Browser                         server.py (this file)                   OpenAI
    -------                         ---------------------                   ------
    mic PCM16 ---- binary WS ---->  WebSession._from_browser ---> Realtime transcription (STT)
    chat UI   <--- JSON events ---  WebSession._from_openai  <---  live transcript events
                                    WebSession._respond:
                                        streaming LLM ---------------> chat completions
    speaker   <--- binary WS -----      sentence-by-sentence TTS ----> audio.speech (pcm)

Why a server at all? Your OPENAI_API_KEY must never be sent to the browser
(anyone could read it from the page). So the browser only talks to us, and we talk to OpenAI.

Run from the repo root:
    python -m streaming_voice_agent.web.server
then open http://localhost:8000 in Chrome / Edge / Safari.

Messages between browser and server (over ONE WebSocket at /ws):
    browser -> server
        binary                          100 ms of mic audio (PCM16, 24 kHz, mono)
        {"type": "text", "text": ...}   a typed message (skips STT)
        {"type": "config", "barge_in": bool}
        {"type": "interrupt"}           user pressed "Stop speaking"
        {"type": "playback_done"}       browser finished playing the reply's audio
    server -> browser
        binary                          TTS audio (PCM16, 24 kHz, mono)
        {"type": "ready"} / {"type": "user_partial", "text"} / {"type": "user_final", "text"}
        {"type": "ai_start"} / {"type": "ai_delta", "text"} / {"type": "latency", "seconds"}
        {"type": "ai_audio_done"}       all audio for this reply has been sent
        {"type": "ai_end"}              reply finished (back to listening)
        {"type": "clear_audio"}         stop playback immediately (interrupt)
        {"type": "error", "message"}
"""

import asyncio
import base64
import json
import os
import time
from pathlib import Path

import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Reuse the settings and helpers from the terminal version (main.py), so both
# versions behave the same. Importing main.py also loads .env (OPENAI_API_KEY).
from streaming_voice_agent.main import (
    ECHO_TAIL_SECONDS,
    LLM_MODEL,
    MIN_TTS_CHARS,
    SAMPLE_RATE,
    SENTENCE_END,
    STT_MODEL,
    STT_URL,
    SYSTEM_PROMPT,
    TTS_INSTRUCTIONS,
    TTS_MODEL,
    TTS_VOICE,
    client,
    fade,
)

STATIC_DIR = Path(__file__).parent / "static"
BYTES_PER_SECOND = SAMPLE_RATE * 2  # int16 mono

app = FastAPI(title="Streaming Voice Agent")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    # One browser tab = one WebSocket = one WebSession (its own conversation history).
    # here we accept the connection and then hand it off to a WebSession instance.
    await ws.accept()
    #here we create a WebSession instance for this WebSocket connection and run it.
    #The WebSession handles the communication between the browser and the OpenAI API.
    await WebSession(ws).run()


class WebSession:
    """Same pipeline as StreamingVoiceAgent in main.py, but audio comes from / goes to
    the browser over a WebSocket instead of the local mic and speaker.

    Note: there are NO extra threads here. Everything runs as asyncio tasks on the
    server's event loop; the audio threads now live in the browser (AudioWorklets).
    """

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.barge_in = False  # browser can switch this on (headphones)
        self.speaking = False  # True from the start of a reply until the browser finished playing it
        self.turns: asyncio.Queue[str] = asyncio.Queue()  # user sentences waiting for a reply
        self.current: asyncio.Task | None = None  # reply task (kept so we can cancel it)
        self.playback_done = asyncio.Event()  # set when the browser says "playback_done"
        # Several tasks send to the browser; the lock makes sure one message is fully
        # sent before the next one starts.
        self._send_lock = asyncio.Lock()

    # ---------- helpers to send to the browser
    async def send_json(self, **msg):
        async with self._send_lock:
            await self.ws.send_text(json.dumps(msg))

    async def send_audio(self, pcm: bytes):
        async with self._send_lock:
            await self.ws.send_bytes(pcm)

    # ---------- main loop for one browser connection
    async def run(self):
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        try:
            async with websockets.connect(STT_URL, additional_headers=headers) as oai:
                # Same transcription session as the terminal version.
                await oai.send(json.dumps({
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
                await self.send_json(type="ready")
                # Three tasks at once. If the browser disconnects, _from_browser raises
                # WebSocketDisconnect, and the TaskGroup cancels the other two.
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(self._from_browser(oai))
                    tg.create_task(self._from_openai(oai))
                    tg.create_task(self._agent_loop())
        except* WebSocketDisconnect:
            pass  # tab closed or "End conversation" pressed: normal
        except* Exception as eg:
            for e in eg.exceptions:
                print(f"[session error] {e!r}")
            try:
                await self.send_json(type="error", message=str(eg.exceptions[0]))
            except Exception:
                pass  # browser already gone

    # ---------- browser -> server
    async def _from_browser(self, oai):
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()

            if msg.get("bytes") is not None:  # 100 ms of mic audio
                chunk = msg["bytes"]
                if self.speaking and not self.barge_in:
                    chunk = bytes(len(chunk))  # send silence so the agent doesn't hear itself
                await oai.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode(),
                }))
                continue

            data = json.loads(msg["text"])
            kind = data.get("type")
            if kind == "text":  # typed message: goes straight to the LLM
                text = data.get("text", "").strip()
                if text:
                    if self.speaking:
                        await self._interrupt()
                    self.turns.put_nowait(text)
            elif kind == "config":
                self.barge_in = bool(data.get("barge_in"))
            elif kind == "interrupt":
                await self._interrupt()
            elif kind == "playback_done":
                self.playback_done.set()

    # ---------- OpenAI STT -> server
    async def _from_openai(self, oai):
        async for raw in oai:
            event = json.loads(raw)
            kind = event["type"]
            if kind == "input_audio_buffer.speech_started":
                if self.barge_in and self.speaking:
                    await self._interrupt()
            elif kind == "conversation.item.input_audio_transcription.delta":
                await self.send_json(type="user_partial", text=event.get("delta") or "")
            elif kind == "conversation.item.input_audio_transcription.completed":
                text = event["transcript"].strip()
                await self.send_json(type="user_final", text=text)
                if text:
                    self.turns.put_nowait(text)
            elif kind == "error":
                await self.send_json(type="error", message=str(event.get("error")))

    async def _interrupt(self):
        if self.current and not self.current.done():
            self.current.cancel()
        await self.send_json(type="clear_audio")  # browser empties its speaker buffer

    # ---------- replies (same producer/consumer idea as main.py)
    async def _agent_loop(self):
        while True:
            text = await self.turns.get()
            self.current = asyncio.create_task(self._respond(text))
            await asyncio.wait({self.current})  # doesn't raise if cancelled

    async def _respond(self, user_text: str):
        self.messages.append({"role": "user", "content": user_text})
        self.speaking = True
        self.playback_done.clear()
        self._t_user = time.perf_counter()
        self._first_audio = False
        self._audio_bytes = 0
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        reply_parts: list[str] = []
        await self.send_json(type="ai_start")
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._llm_to_sentences(sentences, reply_parts))
                tg.create_task(self._tts_worker(sentences))
            await self.send_json(type="ai_audio_done")
            # The browser plays audio in real time, so wait until it reports it's done
            # (with a safety timeout in case that message never arrives).
            audio_seconds = self._audio_bytes / BYTES_PER_SECOND
            try:
                await asyncio.wait_for(self.playback_done.wait(), timeout=audio_seconds + 5)
            except TimeoutError:
                pass
            await asyncio.sleep(ECHO_TAIL_SECONDS)
        except Exception as e:  # API errors; CancelledError (interrupt) passes through
            await self.send_json(type="clear_audio")
            await self.send_json(type="error", message=repr(e))
        finally:
            reply = "".join(reply_parts).strip()
            if reply:
                self.messages.append({"role": "assistant", "content": reply})
            self.speaking = False
            try:
                await self.send_json(type="ai_end")
            except Exception:
                pass  # browser may have disconnected

    async def _llm_to_sentences(self, out: asyncio.Queue, reply_parts: list[str]):
        stream = await client.chat.completions.create(
            model=LLM_MODEL, messages=self.messages, stream=True
        )
        buffer, pending = "", ""
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue
            reply_parts.append(delta)
            await self.send_json(type="ai_delta", text=delta)  # text appears live in the UI
            buffer += delta
            while m := SENTENCE_END.search(buffer):
                sentence, buffer = buffer[: m.end()].strip(), buffer[m.end():]
                pending = f"{pending} {sentence}".strip()
                if len(pending) >= MIN_TTS_CHARS:  # merge tiny sentences (anti-burp FIX 3a)
                    await out.put(pending)
                    pending = ""
        rest = f"{pending} {buffer}".strip()
        if rest:
            await out.put(rest)
        await out.put(None)

    async def _tts_worker(self, sentences: asyncio.Queue):
        while (sentence := await sentences.get()) is not None:
            async with client.audio.speech.with_streaming_response.create(
                model=TTS_MODEL,
                voice=TTS_VOICE,
                instructions=TTS_INSTRUCTIONS,
                input=sentence,
                response_format="pcm",
            ) as resp:
                held: bytes | None = None  # hold one chunk back so we can fade the last one
                is_first_chunk = True
                async for audio in resp.iter_bytes(chunk_size=4096):
                    if not self._first_audio:
                        self._first_audio = True
                        await self.send_json(type="latency", seconds=round(time.perf_counter() - self._t_user, 2))
                    if held is not None:
                        await self._send_tts(fade(held, True, False) if is_first_chunk else held)
                        is_first_chunk = False
                    held = audio
                if held is not None:
                    await self._send_tts(fade(held, fade_in=is_first_chunk, fade_out=True))

    async def _send_tts(self, pcm: bytes):
        self._audio_bytes += len(pcm)
        await self.send_audio(pcm)


if __name__ == "__main__":
    print("Open http://localhost:8000 in Chrome, Edge or Safari")
    uvicorn.run(app, host="127.0.0.1", port=8000)
