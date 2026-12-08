import asyncio
import json
import logging
import time
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vad-whisper-bridge")

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
MAX_QUEUE_FRAMES = 150
RMS_SPEECH_THRESHOLD = 0.015
SILENCE_HANGOVER_CHUNKS = 12

app = FastAPI(title="Real-Time VAD Whisper Bridge", version="1.0.0")


class BoundedAudioSession:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=MAX_QUEUE_FRAMES)
        self.speech_buffer = bytearray()
        self.silence_counter = 0
        self.in_speech = False
        self.cancelled = False

    def push_frame(self, pcm_bytes: bytes) -> None:
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.audio_queue.put_nowait(pcm_bytes)

    def trigger_barge_in(self) -> None:
        self.cancelled = True
        self.speech_buffer.clear()
        self.silence_counter = 0
        self.in_speech = False
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break


def compute_rms(pcm_bytes: bytes) -> float:
    if not pcm_bytes:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(np.square(samples))))


def run_stt_inference(pcm_payload: bytes) -> str:
    """
    Placeholder for faster-whisper / TensorRT inference call executed off the event loop.
    Replace with WhisperModel.transcribe() on normalized float32 numpy array.
    """
    duration_sec = len(pcm_payload) / (SAMPLE_RATE * BYTES_PER_SAMPLE)
    time.sleep(min(0.08, duration_sec * 0.05))
    return f"[transcribed_{duration_sec:.2f}s_segment]"


async def inference_consumer(session: BoundedAudioSession, websocket: WebSocket) -> None:
    try:
        while True:
            frame = await session.audio_queue.get()
            if session.cancelled:
                session.cancelled = False
                continue

            rms = compute_rms(frame)
            if rms >= RMS_SPEECH_THRESHOLD:
                session.in_speech = True
                session.silence_counter = 0
                session.speech_buffer.extend(frame)
            elif session.in_speech:
                session.silence_counter += 1
                session.speech_buffer.extend(frame)

                if session.silence_counter >= SILENCE_HANGOVER_CHUNKS:
                    utterance = bytes(session.speech_buffer)
                    session.speech_buffer.clear()
                    session.in_speech = False
                    session.silence_counter = 0

                    t0 = time.perf_counter()
                    transcript = await asyncio.to_thread(run_stt_inference, utterance)
                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "transcript",
                                "session_id": session.session_id,
                                "text": transcript,
                                "latency_ms": latency_ms,
                            }
                        )
                    )
    except asyncio.CancelledError:
        logger.info("Inference consumer stopped for session=%s", session.session_id)


@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    session_id = f"sess-{int(time.time() * 1000)}"
    session = BoundedAudioSession(session_id=session_id)
    worker_task: Optional[asyncio.Task[None]] = asyncio.create_task(
        inference_consumer(session, websocket)
    )
    logger.info("Client connected session=%s", session_id)

    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"] is not None:
                session.push_frame(message["bytes"])
            elif "text" in message and message["text"] is not None:
                payload = json.loads(message["text"])
                if payload.get("type") == "barge_in":
                    session.trigger_barge_in()
                    await websocket.send_text(
                        json.dumps({"type": "ack", "event": "barge_in_flushed"})
                    )
    except WebSocketDisconnect:
        logger.info("Client disconnected session=%s", session_id)
    finally:
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)