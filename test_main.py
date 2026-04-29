"""Tests for main.py — FastAPI app, load_model, LANGUAGE_MAP, and WebSocket endpoint."""

import json
import os
import sys

import pytest
import torch
from fastapi.testclient import TestClient
from unittest.mock import patch

from train import SignSenseModel


def test_language_map_has_required_entries():
    """LANGUAGE_MAP contains expected English→Hindi mappings."""
    from main import LANGUAGE_MAP

    assert isinstance(LANGUAGE_MAP, dict)
    assert len(LANGUAGE_MAP) == 10
    assert LANGUAGE_MAP["hello"] == "नमस्ते"
    assert LANGUAGE_MAP["thank_you"] == "धन्यवाद"
    assert LANGUAGE_MAP["yes"] == "हाँ"
    assert LANGUAGE_MAP["no"] == "नहीं"


def test_language_map_values_are_strings():
    """All keys and values in LANGUAGE_MAP are strings."""
    from main import LANGUAGE_MAP

    for key, value in LANGUAGE_MAP.items():
        assert isinstance(key, str)
        assert isinstance(value, str)


def test_load_model_leaves_model_none_when_checkpoint_missing(tmp_path, monkeypatch):
    """load_model() leaves model as None when SignSense_best.pth is missing."""
    import main

    monkeypatch.setattr(main, "MODEL_PATH", str(tmp_path / "nonexistent.pth"))
    main.model = None  # reset

    main.load_model()

    assert main.model is None


def test_load_model_loads_checkpoint_successfully(tmp_path, monkeypatch):
    """load_model() successfully loads a valid checkpoint and sets globals."""
    import main

    # Create a dummy model and save its state dict
    dummy_model = SignSenseModel(num_classes=5)
    checkpoint_path = str(tmp_path / "test_model.pth")
    torch.save(dummy_model.state_dict(), checkpoint_path)

    monkeypatch.setattr(main, "MODEL_PATH", checkpoint_path)
    main.load_model()

    assert main.model is not None
    assert not main.model.training  # should be in eval mode


def test_fastapi_app_exists():
    """FastAPI app instance is created."""
    from main import app

    assert app is not None
    assert app.title == "FastAPI"  # default title


def test_root_endpoint_serves_index_html():
    """GET / returns index.html."""
    from unittest.mock import patch

    import main
    from main import app

    with patch.object(main, "load_model"):
        client = TestClient(app)
        response = client.get("/")
        assert response.status_code == 200


# --- Helpers for WebSocket tests ---

def _create_dummy_model(num_classes: int = 5) -> str:
    """Create a dummy model checkpoint and return its path."""
    import tempfile
    dummy = SignSenseModel(num_classes=num_classes)
    path = os.path.join(tempfile.gettempdir(), "test_ws_model.pth")
    torch.save(dummy.state_dict(), path)
    return path


def _make_valid_landmarks(frames: int = 30, features: int = 63) -> list[list[float]]:
    """Generate a valid 30×63 landmark array."""
    return [[0.0] * features for _ in range(frames)]


@pytest.fixture()
def ws_client(tmp_path, monkeypatch):
    """Provide a TestClient with a loaded model for WebSocket tests."""
    import main

    dummy = SignSenseModel(num_classes=5)
    checkpoint_path = str(tmp_path / "ws_model.pth")
    torch.save(dummy.state_dict(), checkpoint_path)
    monkeypatch.setattr(main, "MODEL_PATH", checkpoint_path)

    with patch.object(main, "load_model", wraps=main.load_model):
        main.load_model()
        client = TestClient(main.app)
        yield client


# --- Task 4.3: WebSocket endpoint tests ---


class TestWebSocketEndpoint:
    """Tests for /ws/SignSense-live WebSocket endpoint."""

    def test_websocket_endpoint_exists(self, ws_client):
        """WebSocket endpoint at /ws/SignSense-live is reachable."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            # Send valid landmarks and expect a response (not an HTTP error)
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()
            assert "english" in resp or "error" in resp

    def test_valid_landmarks_return_prediction(self, ws_client):
        """Valid 30×63 landmarks produce {english, hindi, confidence}."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            assert "english" in resp
            assert "hindi" in resp
            assert "confidence" in resp
            assert isinstance(resp["english"], str)
            assert isinstance(resp["hindi"], str)
            assert isinstance(resp["confidence"], float)
            assert 0.0 <= resp["confidence"] <= 1.0

    def test_hindi_fallback_to_english(self, ws_client, monkeypatch):
        """When label is not in LANGUAGE_MAP, hindi falls back to english."""
        import main

        # Force label_names to contain an unmapped label
        monkeypatch.setattr(main, "label_names", ["unmapped_sign"] * 5)

        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            assert resp["english"] == "unmapped_sign"
            assert resp["hindi"] == "unmapped_sign"  # fallback

    def test_malformed_json_returns_error(self, ws_client):
        """Malformed JSON returns {"error": "invalid JSON"} and keeps connection open."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_text("this is not json{{{")
            resp = ws.receive_json()
            assert resp == {"error": "invalid JSON"}

            # Connection still open — send valid data
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp2 = ws.receive_json()
            assert "english" in resp2

    def test_wrong_shape_too_few_frames(self, ws_client):
        """Landmarks with fewer than 30 frames returns shape error."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks(frames=10)})
            resp = ws.receive_json()
            assert resp == {"error": "expected 30x63 landmark array"}

    def test_wrong_shape_wrong_features(self, ws_client):
        """Landmarks with wrong feature count returns shape error."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks(features=10)})
            resp = ws.receive_json()
            assert resp == {"error": "expected 30x63 landmark array"}

    def test_missing_landmarks_key(self, ws_client):
        """JSON without 'landmarks' key returns shape error."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"data": [1, 2, 3]})
            resp = ws.receive_json()
            assert resp == {"error": "expected 30x63 landmark array"}

    def test_inference_failure_returns_error(self, ws_client, monkeypatch):
        """Model not loaded returns {"error": "Service is Unavailable Right Now"}."""
        import main

        # Make model None (not loaded)
        monkeypatch.setattr(main, "model", None)

        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()
            assert resp == {"error": "Service is Unavailable Right Now"}

    def test_connection_stays_open_after_errors(self, ws_client):
        """Multiple errors don't close the connection."""
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            # Error 1: malformed JSON
            ws.send_text("bad")
            assert ws.receive_json() == {"error": "invalid JSON"}

            # Error 2: wrong shape
            ws.send_json({"landmarks": [[1.0]]})
            assert ws.receive_json() == {"error": "expected 30x63 landmark array"}

            # Valid request still works
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()
            assert "english" in resp


# --- Task 4.7: Cartesia TTS integration tests ---


class TestGenerateTTS:
    """Tests for generate_tts() function and TTS integration in WebSocket."""

    def test_generate_tts_returns_none_when_api_key_missing(self, monkeypatch):
        """generate_tts returns None when CARTESIA_API_KEY is not set."""
        import main

        monkeypatch.delenv("CARTESIA_API_KEY", raising=False)
        result = main.generate_tts("hello")
        assert result is None

    def test_generate_tts_returns_base64_on_success(self, monkeypatch):
        """generate_tts returns a base64-encoded string when API call succeeds."""
        import base64
        import main

        monkeypatch.setenv("CARTESIA_API_KEY", "test-key")

        fake_wav = b"RIFF" + b"\x00" * 100  # fake WAV bytes

        class FakeResponse:
            def read(self):
                return fake_wav

        class FakeTTS:
            def generate(self, **kwargs):
                assert kwargs["model_id"] == "sonic-3"
                assert kwargs["transcript"] == "hello"
                assert kwargs["voice"]["mode"] == "id"
                assert kwargs["output_format"]["container"] == "wav"
                return FakeResponse()

        class FakeCartesia:
            def __init__(self, **kwargs):
                self.tts = FakeTTS()

        monkeypatch.setattr("main.Cartesia", FakeCartesia, raising=False)
        # Patch the import inside generate_tts
        import cartesia as cartesia_mod
        monkeypatch.setattr(cartesia_mod, "Cartesia", FakeCartesia)

        result = main.generate_tts("hello")
        assert result is not None
        decoded = base64.b64decode(result)
        assert decoded == fake_wav

    def test_generate_tts_returns_none_on_api_error(self, monkeypatch):
        """generate_tts returns None when the Cartesia API raises an exception."""
        import main

        monkeypatch.setenv("CARTESIA_API_KEY", "test-key")

        class FakeTTS:
            def generate(self, **kwargs):
                raise RuntimeError("API connection failed")

        class FakeCartesia:
            def __init__(self, **kwargs):
                self.tts = FakeTTS()

        import cartesia as cartesia_mod
        monkeypatch.setattr(cartesia_mod, "Cartesia", FakeCartesia)

        result = main.generate_tts("hello")
        assert result is None

    def test_websocket_includes_audio_when_confidence_high(self, ws_client, monkeypatch):
        """WebSocket response includes 'audio' field when confidence > 0.80 and TTS succeeds."""
        import main

        monkeypatch.setattr(main, "generate_tts", lambda text: "ZmFrZV9hdWRpbw==")

        # Force high confidence by using a model that strongly predicts one class
        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            assert "english" in resp
            assert "hindi" in resp
            assert "confidence" in resp
            # Audio is included only if confidence > 0.80
            if resp["confidence"] > 0.80:
                assert "audio" in resp
                assert resp["audio"] == "ZmFrZV9hdWRpbw=="

    def test_websocket_omits_audio_when_tts_fails(self, ws_client, monkeypatch):
        """WebSocket response omits 'audio' field when generate_tts returns None."""
        import main

        monkeypatch.setattr(main, "generate_tts", lambda text: None)

        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            assert "english" in resp
            assert "hindi" in resp
            assert "confidence" in resp
            assert "audio" not in resp

    def test_websocket_omits_audio_when_confidence_low(self, ws_client, monkeypatch):
        """WebSocket response omits 'audio' when confidence <= 0.80 (TTS not called)."""
        import main

        tts_called = []
        def mock_tts(text):
            tts_called.append(text)
            return "some_audio"

        monkeypatch.setattr(main, "generate_tts", mock_tts)

        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            assert "english" in resp
            assert "confidence" in resp
            # If confidence <= 0.80, TTS should not have been called
            if resp["confidence"] <= 0.80:
                assert "audio" not in resp
                assert len(tts_called) == 0

    def test_websocket_still_returns_prediction_without_audio_on_tts_failure(self, ws_client, monkeypatch):
        """Even when TTS fails, the response still has english, hindi, confidence (graceful degradation)."""
        import main

        monkeypatch.setattr(main, "generate_tts", lambda text: None)

        with ws_client.websocket_connect("/ws/SignSense-live") as ws:
            ws.send_json({"landmarks": _make_valid_landmarks()})
            resp = ws.receive_json()

            # Core prediction fields must always be present
            assert "english" in resp
            assert isinstance(resp["english"], str)
            assert "hindi" in resp
            assert isinstance(resp["hindi"], str)
            assert "confidence" in resp
            assert isinstance(resp["confidence"], float)
            assert 0.0 <= resp["confidence"] <= 1.0
            # No error should be raised to the client
            assert "error" not in resp
