"""Free Text-to-Speech API: FastAPI + edge-tts."""
import asyncio
import logging
import os

import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

MAX_CHARS = int(os.getenv("MAX_CHARS", "10000"))  # per request, not per day
TIMEOUT_SECONDS = 150

log = logging.getLogger("tts")

VOICES = [
    {"id": "hi-IN-SwaraNeural", "name": "Swara (Female)", "group": "Hindi / Hinglish"},
    {"id": "hi-IN-MadhurNeural", "name": "Madhur (Male)", "group": "Hindi / Hinglish"},
    {"id": "en-IN-NeerjaExpressiveNeural", "name": "Neerja Expressive (Female)", "group": "English (India)"},
    {"id": "en-IN-NeerjaNeural", "name": "Neerja (Female)", "group": "English (India)"},
    {"id": "en-IN-PrabhatNeural", "name": "Prabhat (Male)", "group": "English (India)"},
    {"id": "en-US-AvaNeural", "name": "Ava (Female)", "group": "English (US)"},
    {"id": "en-US-EmmaNeural", "name": "Emma (Female)", "group": "English (US)"},
    {"id": "en-US-JennyNeural", "name": "Jenny (Female)", "group": "English (US)"},
    {"id": "en-US-AndrewNeural", "name": "Andrew (Male)", "group": "English (US)"},
    {"id": "en-US-BrianNeural", "name": "Brian (Male)", "group": "English (US)"},
    {"id": "en-US-GuyNeural", "name": "Guy (Male)", "group": "English (US)"},
]
VOICE_IDS = {v["id"] for v in VOICES}

app = FastAPI(title="Free TTS API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# The free instance is small, so only a few generations run at once.
slots = asyncio.Semaphore(3)


class TTSRequest(BaseModel):
    text: str
    voice: str = "hi-IN-SwaraNeural"
    rate: int = Field(0, ge=-50, le=100, description="Speed change in percent")
    pitch: int = Field(0, ge=-50, le=50, description="Pitch change in Hz")


async def synthesize(req: TTSRequest, text: str) -> bytes:
    communicate = edge_tts.Communicate(
        text, req.voice, rate=f"{req.rate:+d}%", pitch=f"{req.pitch:+d}Hz"
    )
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("No audio received")
    return bytes(audio)


@app.api_route("/", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "max_chars": MAX_CHARS}


@app.get("/voices")
def voices():
    return VOICES


@app.post("/generate")
async def generate(req: TTSRequest):
    text = req.text.strip()
    if not any(ch.isalnum() for ch in text):
        raise HTTPException(400, "Please enter some words to speak.")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"Text is too long. Limit is {MAX_CHARS} characters.")
    if req.voice not in VOICE_IDS:
        raise HTTPException(400, "Unknown voice.")

    last_error = None
    async with slots:
        for attempt in range(2):
            try:
                audio = await asyncio.wait_for(synthesize(req, text), TIMEOUT_SECONDS)
                return Response(
                    audio,
                    media_type="audio/mpeg",
                    headers={"Content-Disposition": 'attachment; filename="speech.mp3"'},
                )
            except asyncio.TimeoutError:
                raise HTTPException(504, "Generation took too long. Try shorter text.")
            except Exception as exc:  # network / service errors from edge-tts
                last_error = exc
                log.warning("edge-tts attempt %s failed: %r", attempt + 1, exc)
                await asyncio.sleep(1)

    raise HTTPException(
        502, f"Voice service failed ({type(last_error).__name__}). Try again shortly."
    )
