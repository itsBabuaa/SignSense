# SignSense Inference Server
# Implements: FastAPI app, WebSocket endpoint, model loading, and inference
# See design.md for full specification

import base64
import logging
import os
from contextlib import asynccontextmanager

import json

import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from train import SignSenseModel

# --- Logging setup ---
os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("signsense_inference")
logger.setLevel(logging.INFO)

file_handler = logging.FileHandler("logs/inference_SignSense.log")
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# --- Language Map: English ASL labels → Hindi translations ---
LANGUAGE_MAP: dict[str, str] = {
    "hello": "नमस्ते",
    "thank_you": "धन्यवाद",
    "yes": "हाँ",
    "no": "नहीं",
    "please": "कृपया",
    "sorry": "माफ़ करें",
    "help": "मदद",
    "love": "प्यार",
    "friend": "दोस्त",
    "good": "अच्छा",
}

# --- Module-level globals for model and labels ---
model: SignSenseModel | None = None
label_names: list[str] = []

# --- Cartesia TTS Configuration ---
CARTESIA_VOICE_ID = os.environ.get("CARTESIA_VOICE_ID", "6ccbfb76-1fc6-48f7-b71d-91ac6298247b")


def generate_tts(text: str) -> str | None:
    """Call Cartesia Sonic TTS API to generate audio for the given text.

    Returns base64-encoded WAV audio string, or None on failure.
    Gracefully degrades: logs errors and returns None if API key is missing or request fails.
    """
    api_key = os.environ.get("CARTESIA_API_KEY")
    if not api_key:
        logger.error("CARTESIA_API_KEY not set — skipping TTS")
        return None

    try:
        from cartesia import Cartesia

        client = Cartesia(api_key=api_key)
        response = client.tts.generate(
            model_id="sonic-3",
            transcript=text,
            voice={"mode": "id", "id": CARTESIA_VOICE_ID},
            output_format={
                "container": "wav",
                "sample_rate": 44100,
                "encoding": "pcm_f32le",
            },
        )
        audio_bytes = response.read()
        return base64.b64encode(audio_bytes).decode("utf-8")
    except Exception:
        logger.exception("TTS generation failed for text: %s", text)
        return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan event that triggers model loading on startup."""
    load_model()
    yield


# --- FastAPI app ---
app = FastAPI(lifespan=lifespan)

MODEL_PATH = "SignSense_best.pth"


def load_model() -> None:
    """Load SignSense_best.pth checkpoint on startup.

    Infers num_classes from the checkpoint's fc.weight shape.
    Sets module-level `model` and `label_names` globals.
    If the checkpoint file is missing, logs a warning and leaves model as None
    so the server can still start (WebSocket will return "service unavailable").
    """
    global model, label_names

    if not os.path.exists(MODEL_PATH):
        logger.warning(
            "Model checkpoint not found: %s — server will start without inference capability",
            MODEL_PATH,
        )
        return

    logger.info("Loading model checkpoint from %s", MODEL_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)

    # Infer num_classes from the fully connected layer's weight shape
    num_classes = checkpoint["fc.weight"].shape[0]

    model = SignSenseModel(input_size=63, hidden_size=128, num_layers=2, num_classes=num_classes)
    model.load_state_dict(checkpoint)
    model.eval()

    # Build label_names from LANGUAGE_MAP keys (or from data directory if available)
    # For now, use sorted keys from the checkpoint's class count
    label_names = list(LANGUAGE_MAP.keys())[:num_classes]

    logger.info(
        "Model loaded successfully — %d classes, labels: %s",
        num_classes,
        label_names,
    )


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the frontend index.html at the root path."""
    return FileResponse("index.html")


@app.websocket("/ws/SignSense-live")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Accept landmark JSON (30×63), run inference, return {english, hindi, confidence}.

    Keeps the connection open in a loop. Handles:
    - Malformed JSON → {"error": "invalid JSON"}
    - Wrong shape landmarks → {"error": "expected 30x63 landmark array"}
    - Model inference exception → {"error": "inference failed"}
    - WebSocket disconnection → log and clean up
    """
    await websocket.accept()
    logger.info("WebSocket connection accepted")

    try:
        while True:
            raw = await websocket.receive_text()

            # --- Check if model is loaded ---
            if model is None:
                await websocket.send_json({"error": "Service is Unavailable Right Now"})
                continue

            # --- Parse JSON ---
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                await websocket.send_json({"error": "invalid JSON"})
                continue

            # --- Validate landmarks shape ---
            landmarks = data.get("landmarks")
            if not isinstance(landmarks, list) or len(landmarks) != 30:
                await websocket.send_json({"error": "expected 30x63 landmark array"})
                continue

            valid_shape = True
            for frame in landmarks:
                if not isinstance(frame, list) or len(frame) != 63:
                    valid_shape = False
                    break
            if not valid_shape:
                await websocket.send_json({"error": "expected 30x63 landmark array"})
                continue

            # --- Run inference ---
            try:
                input_tensor = torch.tensor([landmarks], dtype=torch.float32)  # (1, 30, 63)
                with torch.no_grad():
                    logits = model(input_tensor)  # (1, num_classes)
                probs = F.softmax(logits, dim=1)
                confidence, predicted_idx = torch.max(probs, dim=1)

                english_label = label_names[predicted_idx.item()]
                hindi_label = LANGUAGE_MAP.get(english_label, english_label)
                conf_value = round(confidence.item(), 4)

                response_data: dict[str, object] = {
                    "english": english_label,
                    "hindi": hindi_label,
                    "confidence": conf_value,
                }

                # Generate TTS audio for high-confidence predictions
                if conf_value > 0.80:
                    audio_b64 = generate_tts(english_label)
                    if audio_b64 is not None:
                        response_data["audio"] = audio_b64

                await websocket.send_json(response_data)

                logger.info(
                    "Prediction: %s, confidence: %.4f",
                    english_label,
                    conf_value,
                )
            except Exception:
                logger.exception("Inference failed")
                await websocket.send_json({"error": "inference failed"})

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception:
        logger.exception("Unexpected WebSocket error")
    finally:
        logger.info("WebSocket connection cleaned up")
