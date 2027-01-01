from __future__ import annotations

import io
import json
import logging
import platform
import re
import shutil
import sqlite3
import time
import warnings

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import bcrypt
import pytest

from PIL import Image

import meowdb

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from starlette.testclient import TestClient

from meowdb.api.app import create_app
from meowdb.api.request_limits import MAX_BODY_BYTES, MAX_PHOTO_BYTES

_TEST_PASSWORD = "hunter2"
_TEST_HASH = bcrypt.hashpw(_TEST_PASSWORD.encode(), bcrypt.gensalt()).decode()


@pytest.fixture
def tmp_dirs(tmp_path: Path):
    dirs = {
        "db": tmp_path / "test.sqlite",
        "data": tmp_path,
        "wav": tmp_path / "wav",
        "mp3": tmp_path / "mp3",
        "staging": tmp_path / "staging",
        "static": tmp_path / "static",
    }
    dirs["static"].mkdir()
    (dirs["static"] / "index.html").write_text("<html></html>")
    return dirs


@pytest.fixture
def client(tmp_dirs):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.ingest.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.audio.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.sounds.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.sounds.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        patch("meowdb.api.auth.IS_LOCALHOST", True),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            yield tc


@pytest.fixture
def seeded_client(tmp_dirs, silent_wav_bytes):
    wav_dir = tmp_dirs["wav"]
    mp3_dir = tmp_dirs["mp3"]
    wav_dir.mkdir(parents=True, exist_ok=True)
    mp3_dir.mkdir(parents=True, exist_ok=True)

    wav_file = wav_dir / "test.wav"
    mp3_file = mp3_dir / "test.mp3"
    wav_file.write_bytes(silent_wav_bytes)
    mp3_file.write_bytes(b"ID3" + b"\x00" * 100)

    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", wav_dir),
        patch("meowdb.api.app.MP3_DIR", mp3_dir),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", wav_dir),
        patch("meowdb.api.routers.ingest.MP3_DIR", mp3_dir),
        patch("meowdb.api.routers.audio.MP3_DIR", mp3_dir),
        patch("meowdb.api.routers.audio.WAV_DIR", wav_dir),
        patch("meowdb.api.routers.sounds.WAV_DIR", wav_dir),
        patch("meowdb.api.routers.sounds.MP3_DIR", mp3_dir),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        patch("meowdb.api.auth.IS_LOCALHOST", True),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            animal_id = app.state.db.get_animals()[0]["id"]
            app.state.db.add(
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "duration_ms": 1000,
                    "labels": [],
                    "wav_path": str(wav_file),
                    "mp3_path": str(mp3_file),
                    "waveform_data": [0.1, 0.2, 0.3],
                    "peak_dbfs": -10.0,
                    "species_energy_ratio": 2.5,
                    "animal_id": animal_id,
                }
            )
            yield tc


@pytest.mark.integration
def test_list_sounds_empty(client):
    resp = client.get("/api/sounds")
    assert resp.status_code == 200
    data = resp.json()
    assert data["items"] == []
    assert data["total"] == 0
    assert data["limit"] == 50
    assert data["offset"] == 0


@pytest.mark.integration
def test_random_sound_empty_returns_404(client):
    resp = client.get("/api/sounds/random")
    assert resp.status_code == 404


@pytest.mark.integration
def test_random_sound_with_data(seeded_client):
    resp = seeded_client.get("/api/sounds/random")
    assert resp.status_code == 200
    data = resp.json()
    assert "id" in data
    assert data["duration_ms"] == 1000


@pytest.mark.integration
def test_list_sounds_with_data(seeded_client):
    resp = seeded_client.get("/api/sounds")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["duration_ms"] == 1000


@pytest.mark.integration
def test_patch_sound_labels(seeded_client):
    list_resp = seeded_client.get("/api/sounds")
    sound_id = list_resp.json()["items"][0]["id"]

    resp = seeded_client.patch(
        f"/api/sounds/{sound_id}",
        json={"labels": ["cute", "loud"]},
    )
    assert resp.status_code == 200
    assert resp.json()["labels"] == ["cute", "loud"]


@pytest.mark.integration
def test_patch_sound_not_found(client):
    resp = client.patch(
        "/api/sounds/nonexistent-id",
        json={"labels": ["test"]},
    )
    assert resp.status_code == 404


@pytest.mark.integration
def test_delete_sound(seeded_client):
    list_resp = seeded_client.get("/api/sounds")
    sound_id = list_resp.json()["items"][0]["id"]

    resp = seeded_client.delete(f"/api/sounds/{sound_id}")
    assert resp.status_code == 204

    list_resp2 = seeded_client.get("/api/sounds")
    assert list_resp2.json()["total"] == 0


@pytest.mark.integration
def test_delete_sound_not_found(client):
    resp = client.delete("/api/sounds/nonexistent-id")
    assert resp.status_code == 404


@pytest.mark.integration
def test_delete_leaving_single_sound_pool_nulls_score(seeded_client, tmp_dirs):
    """Deleting one of two fingerprinted sounds leaves the remaining with null animal score."""
    db = seeded_client.app.state.db
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))
    animal_id = db.get_animals()[0]["id"]

    # Existing sound from the seeded_client fixture
    sound_id_1 = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    # Add a second sound to the same animal to form a 2-sound pool
    sound_id_2 = db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 750,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -15.0,
            "species_energy_ratio": 1.5,
            "animal_id": animal_id,
        }
    )

    # Seed fingerprints so update_library_uniqueness has scores to recompute on delete
    fingerprint = [0.1] * 120
    db.update_fingerprint(sound_id_1, fingerprint)
    db.update_fingerprint(sound_id_2, fingerprint)

    # Delete the first sound — the router calls update_library_uniqueness(db, [])
    resp = seeded_client.delete(f"/api/sounds/{sound_id_1}")
    assert resp.status_code == 204

    # Single-sound pool: the remaining sound's animal_uniqueness_score must be null
    items = seeded_client.get("/api/sounds").json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == sound_id_2
    assert items[0]["animal_uniqueness_score"] is None


@pytest.mark.integration
def test_play_sound(seeded_client):
    list_resp = seeded_client.get("/api/sounds")
    initial_play_count = list_resp.json()["items"][0]["play_count"]
    sound_id = list_resp.json()["items"][0]["id"]

    resp = seeded_client.post(f"/api/sounds/{sound_id}/play")
    assert resp.status_code == 204

    list_resp2 = seeded_client.get("/api/sounds")
    new_play_count = list_resp2.json()["items"][0]["play_count"]
    assert new_play_count == initial_play_count + 1


@pytest.mark.integration
def test_play_sound_not_found(client):
    response = client.post("/api/sounds/nonexistent-id/play")
    assert response.status_code == 404


@pytest.mark.integration
def test_get_stats_empty(client):
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_sounds"] == 0
    assert data["total_duration_ms"] == 0
    assert data["label_counts"] == {}


@pytest.mark.integration
def test_get_stats_with_data(seeded_client):
    resp = seeded_client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_sounds"] == 1
    assert data["total_duration_ms"] == 1000


@pytest.mark.integration
def test_get_labels_empty(client):
    resp = client.get("/api/labels")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.integration
def test_get_labels_with_data(seeded_client):
    list_resp = seeded_client.get("/api/sounds")
    sound_id = list_resp.json()["items"][0]["id"]
    seeded_client.patch(f"/api/sounds/{sound_id}", json={"labels": ["happy"]})

    resp = seeded_client.get("/api/labels")
    assert resp.status_code == 200
    labels = resp.json()
    assert len(labels) == 1
    assert labels[0]["label"] == "happy"
    assert labels[0]["count"] == 1


@pytest.mark.integration
def test_spa_catch_all(client):
    resp = client.get("/some/unknown/path")
    assert resp.status_code == 200
    assert "html" in resp.headers.get("content-type", "")


@pytest.mark.integration
def test_audio_stream_not_found(client):
    resp = client.get("/api/audio/nonexistent-id")
    assert resp.status_code == 404
    assert "cache-control" not in resp.headers


@pytest.mark.integration
def test_audio_stream_with_data(seeded_client):
    list_resp = seeded_client.get("/api/sounds")
    sound_id = list_resp.json()["items"][0]["id"]

    resp = seeded_client.get(f"/api/audio/{sound_id}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mpeg"


@pytest.mark.integration
def test_audio_wav_stream_with_data(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    resp = seeded_client.get(f"/api/audio/{sound_id}/wav")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"


@pytest.mark.integration
def test_audio_mp3_cache_control_is_immutable(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    resp = seeded_client.get(f"/api/audio/{sound_id}")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "public, max-age=31536000, immutable"


@pytest.mark.integration
def test_audio_wav_cache_control_is_immutable(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    resp = seeded_client.get(f"/api/audio/{sound_id}/wav")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "public, max-age=31536000, immutable"


@pytest.mark.integration
def test_feedback_upvote(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    resp = seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    assert resp.status_code == 204
    data = seeded_client.get("/api/sounds").json()["items"][0]
    assert data["upvote_count"] == 1
    assert data["downvote_count"] == 0


@pytest.mark.integration
def test_feedback_downvote(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    resp = seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "down"})
    assert resp.status_code == 204
    data = seeded_client.get("/api/sounds").json()["items"][0]
    assert data["downvote_count"] == 1
    assert data["upvote_count"] == 0


@pytest.mark.integration
def test_feedback_invalid_vote(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    resp = seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "sideways"})
    assert resp.status_code == 422


@pytest.mark.integration
def test_feedback_not_found(client):
    resp = client.post("/api/sounds/nonexistent-id/feedback", json={"vote": "up"})
    assert resp.status_code == 404


@pytest.mark.integration
def test_feedback_switch_vote(seeded_client):
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    resp = seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "down"})
    assert resp.status_code == 204
    data = seeded_client.get("/api/sounds").json()["items"][0]
    assert data["upvote_count"] == 0
    assert data["downvote_count"] == 1


@pytest.mark.integration
def test_list_sounds_sort_most_downvoted(seeded_client, tmp_dirs):
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))
    animal_id = seeded_client.app.state.db.get_animals()[0]["id"]
    sound_id_1 = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    sound_id_2 = seeded_client.app.state.db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 500,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -10.0,
            "species_energy_ratio": 2.5,
            "animal_id": animal_id,
        }
    )
    seeded_client.post(f"/api/sounds/{sound_id_1}/feedback", json={"vote": "down"})
    seeded_client.post(f"/api/sounds/{sound_id_2}/feedback", json={"vote": "down"})
    seeded_client.cookies.clear()  # a second visitor
    seeded_client.post(f"/api/sounds/{sound_id_2}/feedback", json={"vote": "down"})

    resp = seeded_client.get("/api/sounds?sort=most_downvoted")
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert items[0]["id"] == sound_id_2
    assert items[0]["downvote_count"] == 2


@pytest.mark.integration
def test_list_sounds_sort_most_upvoted(seeded_client, tmp_dirs):
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))
    animal_id = seeded_client.app.state.db.get_animals()[0]["id"]
    sound_id_1 = seeded_client.get("/api/sounds").json()["items"][0]["id"]
    sound_id_2 = seeded_client.app.state.db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 500,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -10.0,
            "species_energy_ratio": 2.5,
            "animal_id": animal_id,
        }
    )
    seeded_client.post(f"/api/sounds/{sound_id_1}/feedback", json={"vote": "up"})
    seeded_client.cookies.clear()  # a second visitor
    seeded_client.post(f"/api/sounds/{sound_id_1}/feedback", json={"vote": "up"})
    seeded_client.post(f"/api/sounds/{sound_id_2}/feedback", json={"vote": "up"})

    resp = seeded_client.get("/api/sounds?sort=most_upvoted")
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert items[0]["id"] == sound_id_1
    assert items[0]["upvote_count"] == 2


@pytest.mark.integration
def test_ingest_job_not_found(client):
    resp = client.get("/api/ingest/nonexistent-job-id")
    assert resp.status_code == 404


@pytest.mark.integration
def test_ingest_delete_not_found(client):
    resp = client.delete("/api/ingest/nonexistent-job-id")
    assert resp.status_code == 404


@pytest.mark.integration
def test_ingest_flow_post_and_poll(tmp_dirs, silent_wav_bytes):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.ingest.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.audio.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.sounds.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.sounds.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        patch("meowdb.api.auth.IS_LOCALHOST", True),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            animal_id = app.state.db.get_animals()[0]["id"]
            wav_bytes = silent_wav_bytes
            resp = tc.post(
                "/api/ingest",
                files={"file": ("test.wav", wav_bytes, "audio/wav")},
                data={"animal_id": animal_id},
            )
            assert resp.status_code == 202
            data = resp.json()
            assert data["status"] == "uploaded"
            job_id = data["job_id"]
            assert job_id

            assert data["animal_id"] == animal_id

            poll_resp = tc.get(f"/api/ingest/{job_id}")
            assert poll_resp.status_code == 200
            assert poll_resp.json()["job_id"] == job_id


@pytest.mark.integration
def test_ingest_commit(tmp_dirs, silent_wav_bytes):
    wav_dir = tmp_dirs["wav"]
    mp3_dir = tmp_dirs["mp3"]
    staging_dir = tmp_dirs["staging"]
    wav_dir.mkdir(parents=True, exist_ok=True)
    mp3_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", wav_dir),
        patch("meowdb.api.app.MP3_DIR", mp3_dir),
        patch("meowdb.api.app.STAGING_DIR", staging_dir),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", staging_dir),
        patch("meowdb.api.routers.ingest.WAV_DIR", wav_dir),
        patch("meowdb.api.routers.ingest.MP3_DIR", mp3_dir),
        patch("meowdb.api.routers.audio.MP3_DIR", mp3_dir),
        patch("meowdb.api.routers.sounds.WAV_DIR", wav_dir),
        patch("meowdb.api.routers.sounds.MP3_DIR", mp3_dir),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        patch("meowdb.api.auth.IS_LOCALHOST", True),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            db = app.state.db
            animal_id = db.get_animals()[0]["id"]
            job_id = db.create_job("test.wav", animal_id)
            job_staging = staging_dir / job_id
            job_staging.mkdir(parents=True)
            seg_wav = job_staging / "seg_000.wav"
            seg_mp3 = job_staging / "seg_000.mp3"
            seg_wav.write_bytes(silent_wav_bytes)
            seg_mp3.write_bytes(b"\xff\xfb" + b"\x00" * 100)

            db.add_segments(
                job_id,
                [
                    {
                        "index": 0,
                        "duration_ms": 500,
                        "wav_path": str(seg_wav),
                        "waveform_data": [0.1, 0.2],
                        "peak_dbfs": -12.0,
                        "species_energy_ratio": 2.0,
                    }
                ],
            )
            db.update_job_status(job_id, "ready")

            poll_resp = tc.get(f"/api/ingest/{job_id}")
            assert poll_resp.status_code == 200
            seg_id = poll_resp.json()["segments"][0]["id"]

            commit_resp = tc.post(
                f"/api/ingest/{job_id}/commit",
                json={"accepted_ids": [seg_id], "rejected_ids": []},
            )
            assert commit_resp.status_code == 200
            data = commit_resp.json()
            assert len(data["sound_ids"]) == 1
            assert data["rejected_count"] == 0


@pytest.mark.integration
def test_stream_source_audio(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    resp = client.get(f"/api/ingest/{job_id}/source")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/")
    assert len(resp.content) > 0


@pytest.mark.integration
def test_ingest_source_traversal_job_id_denied(client):
    with patch.object(
        client.app.state.db, "get_job", return_value={"id": "..", "status": "uploaded"}
    ):
        resp = client.get("/api/ingest/%2e%2e/source")
    assert resp.status_code == 403


@pytest.mark.integration
def test_detect_regions(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    resp = client.post(f"/api/ingest/{job_id}/detect")
    assert resp.status_code == 200
    data = resp.json()
    assert "regions" in data
    # Silent audio may return 0 regions — that's fine
    assert isinstance(data["regions"], list)


@pytest.mark.integration
def test_detect_regions_dog_animal(client, silent_wav_bytes):
    """A dog animal's job is processed with the canine profile, not the cat default.

    Silence detects as [] under every profile, so the routing itself is asserted:
    the processor the route builds for this job must carry the dog config.
    """
    from meowdb.api.routers.ingest import _processor_for_job

    resp = client.post("/api/animals", json={"name": "Rex", "species": "dog"})
    animal_id = resp.json()["id"]
    resp = client.post(
        "/api/ingest",
        files={"file": ("bark.wav", io.BytesIO(silent_wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    db = client.app.state.db
    seg = _processor_for_job(db, db.get_job(job_id)).config.segmentation
    assert seg.classifier == "canine"
    assert seg.reference_mode == "highpass"
    assert seg.band_low_hz == 150.0

    resp = client.post(f"/api/ingest/{job_id}/detect")
    assert resp.status_code == 200
    assert resp.json()["regions"] == []


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_clip_and_commit(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    # Clip a region from the uploaded file (default audio is 1 second)
    resp = client.post(
        f"/api/ingest/{job_id}/clip",
        json={"regions": [{"start_ms": 0, "end_ms": 500}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["sound_ids"]) == 1
    assert data["rejected_count"] == 0


@pytest.mark.integration
def test_clip_empty_regions_rejected(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    resp = client.post(
        f"/api/ingest/{job_id}/clip",
        json={"regions": []},
    )
    assert resp.status_code == 400


@pytest.mark.integration
def test_clip_inverted_region_rejected(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    resp = client.post(
        f"/api/ingest/{job_id}/clip",
        json={"regions": [{"start_ms": 500, "end_ms": 100}]},
    )
    assert resp.status_code == 422


@pytest.mark.integration
def test_clip_negative_region_rejected(client, silent_wav_bytes):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    wav_bytes = silent_wav_bytes
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
        data={"animal_id": animal_id},
    )
    job_id = resp.json()["job_id"]

    resp = client.post(
        f"/api/ingest/{job_id}/clip",
        json={"regions": [{"start_ms": -100, "end_ms": 500}]},
    )
    assert resp.status_code == 422


@pytest.mark.integration
def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.integration
def test_health_returns_503_when_db_unreachable(client):
    with patch("meowdb.db.MeowDB.ping", return_value=False):
        resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "error"}


@pytest.mark.integration
def test_about_returns_expected_fields(client):
    resp = client.get("/api/about")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "version",
        "git_sha",
        "build_time",
        "uptime_seconds",
        "auth_mode",
        "python_version",
        "sqlite_version",
    }
    assert body["version"] == meowdb.__version__
    assert isinstance(body["uptime_seconds"], float)
    assert body["uptime_seconds"] >= 0
    assert body["python_version"] == platform.python_version()
    assert body["sqlite_version"] == sqlite3.sqlite_version


@pytest.mark.integration
def test_about_reads_build_metadata_from_env(client, monkeypatch):
    monkeypatch.setenv("MEOWDB_GIT_SHA", "abc1234")
    monkeypatch.setenv("MEOWDB_BUILD_TIME", "2026-08-08T00:00:00Z")
    body = client.get("/api/about").json()
    assert body["git_sha"] == "abc1234"
    assert body["build_time"] == "2026-08-08T00:00:00Z"


@pytest.mark.integration
def test_about_build_metadata_defaults_when_env_unset(client, monkeypatch):
    monkeypatch.delenv("MEOWDB_GIT_SHA", raising=False)
    monkeypatch.delenv("MEOWDB_BUILD_TIME", raising=False)
    body = client.get("/api/about").json()
    assert body["git_sha"] == "dev"
    assert body["build_time"] == ""


# The about router reads config at request time, so these patch its import site
# per-test rather than in the client fixture (which is at the nested-block limit).
@pytest.mark.integration
def test_about_auth_mode_reflects_password_hash(client):
    with (
        patch("meowdb.api.routers.about.PASSWORD_HASH", ""),
        patch("meowdb.api.routers.about.IS_LOCALHOST", True),
    ):
        assert client.get("/api/about").json()["auth_mode"] == "Open (local)"
    with (
        patch("meowdb.api.routers.about.PASSWORD_HASH", _TEST_HASH),
        patch("meowdb.api.routers.about.IS_LOCALHOST", True),
    ):
        assert client.get("/api/about").json()["auth_mode"] == "Password-protected"


@pytest.mark.integration
def test_about_auth_mode_is_protected_when_not_localhost(client):
    with (
        patch("meowdb.api.routers.about.PASSWORD_HASH", ""),
        patch("meowdb.api.routers.about.IS_LOCALHOST", False),
    ):
        assert client.get("/api/about").json()["auth_mode"] == "Password-protected"


@pytest.mark.integration
def test_about_absent_from_openapi_schema(client):
    schema = client.get("/openapi.json").json()
    assert "/api/about" not in schema["paths"]


@pytest.fixture
def auth_client(tmp_dirs):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.ingest.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.audio.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.sounds.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.sounds.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.IS_LOCALHOST", False),
        patch("meowdb.api.auth.PASSWORD_HASH", _TEST_HASH),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            yield tc


@pytest.mark.integration
def test_auth_status_unauthenticated(auth_client):
    resp = auth_client.get("/api/auth/status")
    assert resp.status_code == 200
    assert resp.json() == {"authenticated": False, "auth_required": True}


@pytest.mark.integration
def test_login_wrong_password(auth_client):
    from meowdb.api import auth as auth_module

    resp = auth_client.post("/api/auth/login", json={"password": "wrongpassword"})
    assert resp.status_code == 401
    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_login_no_password_configured(tmp_dirs):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.ingest.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.audio.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.sounds.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.sounds.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            resp = tc.post("/api/auth/login", json={"password": "anything"})
            assert resp.status_code == 503


@pytest.mark.integration
def test_login_success_and_auth_status(auth_client):
    resp = auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    status_resp = auth_client.get("/api/auth/status")
    assert status_resp.json() == {"authenticated": True, "auth_required": True}


@pytest.mark.integration
def test_delete_sound_requires_auth(auth_client):
    resp = auth_client.delete("/api/sounds/nonexistent-id")
    assert resp.status_code == 401


@pytest.mark.integration
def test_public_endpoint_without_auth(auth_client):
    resp = auth_client.get("/api/sounds")
    assert resp.status_code == 200


@pytest.mark.integration
def test_logout(auth_client):
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})

    resp = auth_client.post("/api/auth/logout")
    assert resp.status_code == 200

    resp = auth_client.delete("/api/sounds/nonexistent-id")
    assert resp.status_code == 401


@pytest.mark.integration
def test_brute_force_lockout(auth_client):
    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()

    for _ in range(5):
        auth_client.post("/api/auth/login", json={"password": "wrong"})

    resp = auth_client.post("/api/auth/login", json={"password": "wrong"})
    assert resp.status_code == 429

    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_patch_sound_requires_auth(auth_client):
    resp = auth_client.patch("/api/sounds/nonexistent-id", json={"labels": ["test"]})
    assert resp.status_code == 401


@pytest.mark.integration
def test_login_grants_access_to_protected_endpoint(auth_client):
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
    resp = auth_client.patch("/api/sounds/nonexistent-id", json={"labels": ["test"]})
    assert resp.status_code == 404  # 404 not found, not 401 unauthorized


@pytest.mark.integration
def test_form_encoded_ingest_without_session_returns_401(auth_client):
    resp = auth_client.post(
        "/api/ingest",
        content=b"a=" + b"x" * 4096,
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert resp.status_code == 401


@pytest.mark.integration
def test_oversized_declared_upload_without_session_returns_json_401(auth_client):
    animal_id = auth_client.app.state.db.get_animals()[0]["id"]
    resp = auth_client.post(
        f"/api/animals/{animal_id}/photos",
        content=b"x" * (5 * 1024 * 1024),
        headers={
            "content-type": "multipart/form-data; boundary=x",
            "origin": "http://localhost:8000",
        },
    )
    assert resp.status_code == 401
    assert resp.json() == {"detail": "Authentication required"}
    assert resp.headers["access-control-allow-origin"] == "http://localhost:8000"


@pytest.mark.integration
def test_ingest_requires_auth(auth_client, silent_wav_bytes):
    wav_bytes = silent_wav_bytes
    resp = auth_client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(wav_bytes), "audio/wav")},
    )
    assert resp.status_code == 401


@pytest.mark.integration
def test_auth_bypass_requires_localhost(tmp_dirs):
    """Empty PASSWORD_HASH with a public HOST still enforces auth."""
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.routers.ingest.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.routers.ingest.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.ingest.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.audio.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.routers.sounds.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.routers.sounds.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        patch("meowdb.api.app.IS_LOCALHOST", True),
        patch("meowdb.api.auth.PASSWORD_HASH", ""),
        patch("meowdb.api.auth.IS_LOCALHOST", False),  # public host, bypass should NOT trigger
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as tc:
            resp = tc.delete("/api/sounds/nonexistent-id")
            assert resp.status_code == 401


@pytest.mark.integration
def test_brute_force_lockout_expires(auth_client):
    from unittest.mock import patch as mock_patch

    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()

    # Trigger lockout
    for _ in range(5):
        auth_client.post("/api/auth/login", json={"password": "wrong"})

    # Verify locked
    resp = auth_client.post("/api/auth/login", json={"password": "wrong"})
    assert resp.status_code == 429

    # Simulate time advancing past lockout expiry (base is 30s, we jump 31s)
    import time as time_module

    real_time = time_module.time()
    with mock_patch("meowdb.api.auth.time") as mock_time:
        mock_time.time.return_value = real_time + 31
        resp = auth_client.post("/api/auth/login", json={"password": "wrong"})
        # After expiry one more attempt is allowed and checked (401, not 429)
        assert resp.status_code == 401

    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_repeat_lockout_doubles(auth_client):
    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()
    for _ in range(5):
        auth_client.post("/api/auth/login", json={"password": "wrong"})

    start = time.time()
    with patch("meowdb.api.auth.time") as mock_time:
        mock_time.time.return_value = start + 31
        assert auth_client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
        # The sixth failure locks for 60 s, not a fresh 30 s
        mock_time.time.return_value = start + 31 + 45
        resp = auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
        assert resp.status_code == 429

    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_failure_record_over_an_hour_old_is_dropped(auth_client):
    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()
    for _ in range(5):
        auth_client.post("/api/auth/login", json={"password": "wrong"})

    with patch("meowdb.api.auth.time") as mock_time:
        mock_time.time.return_value = time.time() + 3601
        resp = auth_client.post("/api/auth/login", json={"password": "wrong"})

    assert resp.status_code == 401
    assert auth_module._failed_attempts.popitem()[1][0] == 1


@pytest.mark.unit
def test_failure_records_evict_oldest_past_cap():
    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()
    with patch("meowdb.api.auth._MAX_TRACKED_ADDRESSES", 3):
        for ip in ("a", "b", "c", "a", "d"):
            auth_module._record_failure(ip)

    assert list(auth_module._failed_attempts) == ["c", "a", "d"]
    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_second_login_deletes_previous_session_row(auth_client):
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})

    db = auth_client.app.state.db
    assert db._conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 1


@pytest.mark.unit
def test_startup_sweep_removes_other_password_and_expired_sessions(tmp_path):
    from meowdb.db import MeowDB

    db = MeowDB(tmp_path / "db.sqlite")
    keep = db.create_auth_session("current", time.time() + 60)
    db._conn.executemany(
        "INSERT INTO auth_sessions VALUES (?, ?, ?)",
        [("old", "previous", time.time() + 60), ("expired", "current", time.time() - 1)],
    )
    db.delete_stale_auth_sessions("current")

    rows = db._conn.execute("SELECT id FROM auth_sessions").fetchall()
    assert [r[0] for r in rows] == [keep]

    db.delete_stale_auth_sessions(None)
    assert db._conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    db.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("header", "logged"),
    [("203.0.113.7", "203.0.113.7"), ('1.2.3.4" injected', "testclient")],
)
def test_login_failure_logs_valid_cf_address_only(auth_client, caplog, header, logged):
    from meowdb.api import auth as auth_module

    auth_module._failed_attempts.clear()
    with caplog.at_level("WARNING", logger="meowdb.api.auth"):
        auth_client.post(
            "/api/auth/login", json={"password": "wrong"}, headers={"cf-connecting-ip": header}
        )

    assert f"Login failure from {logged} (attempt 1)" in caplog.text
    auth_module._failed_attempts.clear()


@pytest.mark.integration
def test_copied_cookie_after_logout_returns_401(auth_client):
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
    copied = dict(auth_client.cookies)

    auth_client.post("/api/auth/logout")
    auth_client.cookies.update(copied)

    resp = auth_client.patch("/api/sounds/nonexistent-id", json={"labels": ["test"]})
    assert resp.status_code == 401


@pytest.mark.integration
def test_password_change_ends_existing_sessions_401(auth_client):
    auth_client.post("/api/auth/login", json={"password": _TEST_PASSWORD})
    new_hash = bcrypt.hashpw(b"a-new-password", bcrypt.gensalt()).decode()

    with patch("meowdb.api.auth.PASSWORD_HASH", new_hash):
        resp = auth_client.patch("/api/sounds/nonexistent-id", json={"labels": ["test"]})
        status = auth_client.get("/api/auth/status").json()

    assert resp.status_code == 401
    assert status["authenticated"] is False


@pytest.mark.integration
@pytest.mark.parametrize("secret", ["", "   ", "local-dev-secret-not-for-production"])
def test_startup_off_localhost_without_session_secret_fails(tmp_dirs, secret):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.SESSION_SECRET", secret),
        patch("meowdb.api.app.IS_LOCALHOST", False),
        pytest.raises(RuntimeError, match="MEOWDB_SESSION_SECRET"),
        TestClient(create_app()),
    ):
        pass


@pytest.mark.integration
def test_auth_status_no_password_localhost(client):
    resp = client.get("/api/auth/status")
    assert resp.status_code == 200
    assert resp.json() == {"authenticated": False, "auth_required": False}


@pytest.mark.integration
def test_no_password_localhost_allows_writes(client):
    resp = client.delete("/api/sounds/nonexistent-id")
    assert resp.status_code == 404  # not 401 — write endpoint accessible without auth


# ---------------------------------------------------------------------------
# Bootstrap injection tests
# ---------------------------------------------------------------------------

_PLACEHOLDER_HTML = (
    "<html><head>"
    "<script>window.__BOOTSTRAP__ = {{BOOTSTRAP_JSON}};</script>"
    "</head><body><!-- {{PHOTO_PRELOAD}} --></body></html>"
)

_BOOTSTRAP_RE = re.compile(r"window\.__BOOTSTRAP__ = (.+?);</script>")


def _bootstrap_from(body: str) -> dict:
    match = _BOOTSTRAP_RE.search(body)
    assert match, "bootstrap script not found in served HTML"
    payload: dict = json.loads(match.group(1))
    return payload


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "black").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.integration
def test_index_bootstrap_injected(seeded_client, tmp_dirs):
    (tmp_dirs["static"] / "index.html").write_text(_PLACEHOLDER_HTML)

    auth_payload = seeded_client.get("/api/auth/status").json()
    resp = seeded_client.get("/")
    body = resp.text

    assert "window.__BOOTSTRAP__ = {" in body
    payload = _bootstrap_from(body)
    assert isinstance(payload["sound_count"], int)
    assert payload["auth"] == auth_payload
    assert "{{BOOTSTRAP_JSON}}" not in body
    assert "{{PHOTO_PRELOAD}}" not in body


@pytest.mark.integration
def test_index_html_source_contains_placeholders():
    # The fixtures serve a synthetic index.html, so pin the real file here:
    # without its placeholders the server's replace is a silent no-op and the
    # frontend quietly falls back to API calls — no other test would fail.
    html = (Path(__file__).parents[2] / "src" / "meowdb" / "static" / "index.html").read_text()
    assert "window.__BOOTSTRAP__ = {{BOOTSTRAP_JSON}};" in html
    assert "<!-- {{PHOTO_PRELOAD}} -->" in html


@pytest.mark.integration
def test_index_bootstrap_no_photos(client, tmp_dirs):
    (tmp_dirs["static"] / "index.html").write_text(_PLACEHOLDER_HTML)

    resp = client.get("/")
    body = resp.text
    payload = _bootstrap_from(body)

    assert payload["photo"] is None
    assert 'rel="preload"' not in body


@pytest.mark.integration
def test_index_photo_preload_only_on_root(client, tmp_dirs):
    (tmp_dirs["static"] / "index.html").write_text(_PLACEHOLDER_HTML)
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    animal_id = client.app.state.db.get_animals()[0]["id"]
    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        upload_resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
    assert upload_resp.status_code == 201

    root_resp = client.get("/")
    root_body = root_resp.text
    root_payload = _bootstrap_from(root_body)

    assert root_payload["photo"] is not None
    assert '<link rel="preload" as="image"' in root_body
    image_url = root_payload["photo"]["image_url"]
    assert f'href="{image_url}"' in root_body

    stats_resp = client.get("/stats")
    stats_body = stats_resp.text
    stats_payload = _bootstrap_from(stats_body)

    assert '<link rel="preload"' not in stats_body
    assert stats_payload["photo"] is not None


# ---------------------------------------------------------------------------
# Animals CRUD tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_list_animals_includes_squishy(client):
    resp = client.get("/api/animals")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) >= 1
    squishy = next((a for a in data["items"] if a["name"] == "Squishy"), None)
    assert squishy is not None
    assert squishy["species"] == "cat"
    assert "sound_count" in squishy
    assert "photo_count" in squishy


@pytest.mark.integration
def test_create_animal_requires_auth(auth_client):
    resp = auth_client.post("/api/animals", json={"name": "Rex", "species": "dog"})
    assert resp.status_code == 401


@pytest.mark.integration
def test_create_animal(client):
    resp = client.post("/api/animals", json={"name": "Rex", "species": "dog"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["name"] == "Rex"
    assert data["species"] == "dog"
    assert data["sound_count"] == 0
    assert data["photo_count"] == 0
    assert "id" in data


@pytest.mark.integration
def test_created_animal_appears_in_list(client):
    client.post("/api/animals", json={"name": "Buddy", "species": "dog"})
    resp = client.get("/api/animals")
    names = [a["name"] for a in resp.json()["items"]]
    assert "Buddy" in names


@pytest.mark.integration
def test_delete_animal_cascades_sounds(seeded_client):
    animal_id = seeded_client.app.state.db.get_animals()[0]["id"]
    # Squishy already has 1 sound from the seeded_client fixture
    assert seeded_client.get("/api/sounds").json()["total"] == 1

    resp = seeded_client.delete(f"/api/animals/{animal_id}")
    assert resp.status_code == 204

    # Animal is gone
    assert seeded_client.get("/api/animals").json()["items"] == []
    # Sound cascaded away
    assert seeded_client.get("/api/sounds").json()["total"] == 0


@pytest.mark.integration
def test_delete_animal_not_found(client):
    resp = client.delete("/api/animals/nonexistent-id")
    assert resp.status_code == 404


@pytest.mark.integration
def test_delete_animal_returns_404_after(client):
    resp = client.post("/api/animals", json={"name": "Temp", "species": "cat"})
    animal_id = resp.json()["id"]

    client.delete(f"/api/animals/{animal_id}")
    resp2 = client.delete(f"/api/animals/{animal_id}")
    assert resp2.status_code == 404


# ---------------------------------------------------------------------------
# /sounds/random — photo embedding and cross-animal isolation
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_random_sound_photo_null_when_no_photos(seeded_client):
    # Squishy has a sound but no photos — photo field must be null
    resp = seeded_client.get("/api/sounds/random")
    assert resp.status_code == 200
    data = resp.json()
    assert data["photo"] is None


@pytest.mark.integration
def test_random_sound_embeds_photo_from_own_animal(seeded_client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = seeded_client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        upload_resp = seeded_client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
    assert upload_resp.status_code == 201

    resp = seeded_client.get("/api/sounds/random")
    assert resp.status_code == 200
    data = resp.json()
    assert data["photo"] is not None
    assert data["photo"]["animal_id"] == animal_id


@pytest.mark.integration
def test_random_sound_no_cross_animal_photo_fallback(seeded_client, tmp_dirs):
    # Squishy has a sound (seeded) but no photos.
    # Rex has a photo but no sounds.
    # Random sound belongs to Squishy → photo must be null, not Rex's photo.
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)

    db = seeded_client.app.state.db
    rex_id = db.add_animal("Rex", "dog")

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        seeded_client.post(
            f"/api/animals/{rex_id}/photos",
            files={"file": ("dog.png", _png_bytes(), "image/png")},
        )

    resp = seeded_client.get("/api/sounds/random")
    assert resp.status_code == 200
    data = resp.json()
    # Photo is null — no cross-animal fallback to Rex's photo
    assert data["photo"] is None


# ---------------------------------------------------------------------------
# animal_id filter on GET /sounds
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_list_sounds_filter_by_animal_id(seeded_client, tmp_dirs):
    db = seeded_client.app.state.db
    squishy_id = db.get_animals()[0]["id"]
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))

    # Add a second animal with its own sound
    rex_id = db.add_animal("Rex", "dog")
    db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 500,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -10.0,
            "species_energy_ratio": 2.5,
            "animal_id": rex_id,
        }
    )

    squishy_resp = seeded_client.get(f"/api/sounds?animal_id={squishy_id}")
    assert squishy_resp.status_code == 200
    squishy_data = squishy_resp.json()
    assert squishy_data["total"] == 1
    assert squishy_data["items"][0]["animal_id"] == squishy_id

    rex_resp = seeded_client.get(f"/api/sounds?animal_id={rex_id}")
    assert rex_resp.json()["total"] == 1
    assert rex_resp.json()["items"][0]["animal_id"] == rex_id


# ---------------------------------------------------------------------------
# Ingest animal_id validation
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_ingest_requires_animal_id_field(client, silent_wav_bytes):
    # Missing animal_id form field → 422 Unprocessable Entity
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(silent_wav_bytes), "audio/wav")},
    )
    assert resp.status_code == 422


@pytest.mark.integration
def test_ingest_unknown_animal_id_returns_404(client, silent_wav_bytes):
    resp = client.post(
        "/api/ingest",
        files={"file": ("test.wav", io.BytesIO(silent_wav_bytes), "audio/wav")},
        data={"animal_id": "nonexistent-animal-id"},
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Animal-scoped photo endpoints
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_animal_photo_upload_and_list(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        upload_resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
        assert upload_resp.status_code == 201
        photo_data = upload_resp.json()
        assert photo_data["animal_id"] == animal_id

        list_resp = client.get(f"/api/animals/{animal_id}/photos")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["items"]) == 1
    assert list_resp.json()["items"][0]["id"] == photo_data["id"]


@pytest.mark.integration
def test_animal_photo_upload_requires_auth(auth_client, tmp_dirs):
    animal_id = auth_client.app.state.db.get_animals()[0]["id"]
    resp = auth_client.post(
        f"/api/animals/{animal_id}/photos",
        files={"file": ("cat.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 401


@pytest.mark.integration
def test_animal_photo_upload_unreadable_image_returns_400(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir):
        resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.jpg", b"<html>not an image</html>", "image/jpeg")},
        )

    assert resp.status_code == 400
    assert list(photos_dir.iterdir()) == []
    assert client.app.state.db.get_photos(animal_id=animal_id) == []


@pytest.mark.integration
def test_json_body_without_length_over_limit_returns_413(client):
    def chunks() -> Iterator[bytes]:
        for _ in range(3):
            yield b" " * (MAX_BODY_BYTES // 2)

    resp = client.post(
        "/api/auth/login", content=chunks(), headers={"content-type": "application/json"}
    )

    assert resp.status_code == 413


@pytest.mark.integration
def test_animal_photo_upload_over_limit_returns_413(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir):
        resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", b"x" * (MAX_PHOTO_BYTES + 1), "image/png")},
        )

    assert resp.status_code == 413
    assert list(photos_dir.iterdir()) == []


@pytest.mark.integration
def test_animal_photo_random_empty_returns_404(client):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    resp = client.get(f"/api/animals/{animal_id}/photos/random")
    assert resp.status_code == 404


@pytest.mark.integration
def test_animal_photo_random_with_photo(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
        resp = client.get(f"/api/animals/{animal_id}/photos/random")
    assert resp.status_code == 200
    assert resp.json()["animal_id"] == animal_id


@pytest.mark.integration
def test_animal_photo_delete(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        upload_resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
        photo_id = upload_resp.json()["id"]

        del_resp = client.delete(f"/api/animals/{animal_id}/photos/{photo_id}")
    assert del_resp.status_code == 204

    list_resp = client.get(f"/api/animals/{animal_id}/photos")
    assert list_resp.json()["items"] == []


@pytest.mark.integration
def test_animal_photo_edit_rotate(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        upload_resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
        assert upload_resp.status_code == 201
        photo_id = upload_resp.json()["id"]

        edit_resp = client.post(
            f"/api/animals/{animal_id}/photos/{photo_id}/edit",
            json={"action": "rotate", "direction": "cw"},
        )
    assert edit_resp.status_code == 200
    assert edit_resp.json()["animal_id"] == animal_id


@pytest.mark.integration
def test_animal_photo_upload_heic_accepted_and_converted_to_webp(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 100, 50)).save(buf, format="HEIF")
    heic_bytes = buf.getvalue()

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        resp = client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("photo.heic", heic_bytes, "image/heic")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["animal_id"] == animal_id
    assert data["filename"].endswith(".webp")


@pytest.mark.integration
def test_animal_photo_upload_unsupported_suffix_returns_400(client):
    animal_id = client.app.state.db.get_animals()[0]["id"]
    resp = client.post(
        f"/api/animals/{animal_id}/photos",
        files={"file": ("doc.bmp", b"fake", "image/bmp")},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Global /photos/random
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_global_random_photo_returns_404_when_empty(client):
    resp = client.get("/api/photos/random")
    assert resp.status_code == 404


@pytest.mark.integration
def test_global_random_photo_includes_animal_id(client, tmp_dirs):
    photos_dir = tmp_dirs["data"] / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    animal_id = client.app.state.db.get_animals()[0]["id"]

    with (
        patch("meowdb.api.routers.animals.PHOTOS_DIR", photos_dir),
        patch("meowdb.api.routers.photos.PHOTOS_DIR", photos_dir),
    ):
        client.post(
            f"/api/animals/{animal_id}/photos",
            files={"file": ("cat.png", _png_bytes(), "image/png")},
        )
        resp = client.get("/api/photos/random")
    assert resp.status_code == 200
    data = resp.json()
    assert "animal_id" in data
    assert data["animal_id"] == animal_id


# ---------------------------------------------------------------------------
# Stats — renamed keys and species_counts
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_stats_has_renamed_keys(client):
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    # Renamed from total_meows
    assert "total_sounds" in data
    assert "total_duration_ms" in data
    assert "first_sound_at" in data
    assert "species_counts" in data
    # Removed key must not be present
    assert "total_meows" not in data


@pytest.mark.integration
def test_stats_species_counts(seeded_client, tmp_dirs):
    db = seeded_client.app.state.db
    rex_id = db.add_animal("Rex", "dog")
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))
    db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 500,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -10.0,
            "species_energy_ratio": 2.5,
            "animal_id": rex_id,
        }
    )

    resp = seeded_client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_sounds"] == 2
    assert data["species_counts"]["cat"] == 1
    assert data["species_counts"]["dog"] == 1


# ---------------------------------------------------------------------------
# Bootstrap — sound_count and animals list
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_bootstrap_contains_sound_count_and_animals(seeded_client, tmp_dirs):
    (tmp_dirs["static"] / "index.html").write_text(_PLACEHOLDER_HTML)

    resp = seeded_client.get("/")
    assert resp.status_code == 200
    payload = _bootstrap_from(resp.text)

    assert "sound_count" in payload
    assert isinstance(payload["sound_count"], int)
    assert "animals" in payload
    assert isinstance(payload["animals"], list)
    squishy = next((a for a in payload["animals"] if a["name"] == "Squishy"), None)
    assert squishy is not None


# ---------------------------------------------------------------------------
# animal_name / animal_species on sound endpoints
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_list_sounds_include_animal_fields(seeded_client):
    """List endpoint exposes animal_name and animal_species on each sound item."""
    resp = seeded_client.get("/api/sounds")
    assert resp.status_code == 200
    item = resp.json()["items"][0]
    assert item["animal_name"] == "Squishy"
    assert item["animal_species"] == "cat"


@pytest.mark.integration
def test_random_sound_includes_animal_fields(seeded_client):
    """Random endpoint exposes animal_name and animal_species."""
    resp = seeded_client.get("/api/sounds/random")
    assert resp.status_code == 200
    data = resp.json()
    assert data["animal_name"] == "Squishy"
    assert data["animal_species"] == "cat"


# ---------------------------------------------------------------------------
# DELETE /api/animals/{id} recomputes species uniqueness scores
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_delete_animal_recomputes_species_scores(seeded_client, tmp_dirs):
    """Deleting one of two same-species animals nulls the surviving sound's species score."""
    db = seeded_client.app.state.db
    wav_file = next(tmp_dirs["wav"].glob("*.wav"))
    mp3_file = next(tmp_dirs["mp3"].glob("*.mp3"))

    # Squishy (cat) already has one sound from the fixture
    sound_id_1 = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    # Second cat animal with one sound — species pool = 2, animal pool = 1 each
    mochi_id = db.add_animal("Mochi", "cat")
    sound_id_2 = db.add(
        {
            "timestamp": "2026-01-02T00:00:00",
            "duration_ms": 750,
            "labels": [],
            "wav_path": str(wav_file),
            "mp3_path": str(mp3_file),
            "waveform_data": [],
            "peak_dbfs": -15.0,
            "species_energy_ratio": 1.5,
            "animal_id": mochi_id,
        }
    )

    # Seed fingerprints so update_library_uniqueness has data to recompute
    fingerprint = [0.1] * 120
    db.update_fingerprint(sound_id_1, fingerprint)
    db.update_fingerprint(sound_id_2, fingerprint)

    # Pre-set non-null species scores to confirm they exist before deletion
    db.update_uniqueness_scores_bulk(
        animal_scores={},
        species_scores={sound_id_1: 50.0, sound_id_2: 50.0},
    )

    # Delete Mochi → species pool shrinks to 1 → Squishy's sound score must become null
    resp = seeded_client.delete(f"/api/animals/{mochi_id}")
    assert resp.status_code == 204

    items = seeded_client.get("/api/sounds").json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == sound_id_1
    assert items[0]["species_uniqueness_score"] is None


# ---------------------------------------------------------------------------
# Stats leaderboard items include mp3_url
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_stats_leaderboard_items_include_mp3_url(seeded_client):
    """Stats leaderboard items carry a non-null mp3_url for sounds that have an mp3."""
    sound_id = seeded_client.get("/api/sounds").json()["items"][0]["id"]

    resp = seeded_client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()

    # The seeded sound appears in recent (newest 10 by created_at)
    assert len(data["recent"]) >= 1
    recent_item = next((s for s in data["recent"] if s["id"] == sound_id), None)
    assert recent_item is not None
    assert recent_item["mp3_url"] == f"/api/audio/{sound_id}"


# ---------------------------------------------------------------------------
# POST /api/animals — species validation
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_create_animal_unknown_species_rejected(client):
    """POST /api/animals with an unregistered species returns 400."""
    resp = client.post("/api/animals", json={"name": "Kanga", "species": "kangaroo"})
    assert resp.status_code == 400

    # Mixed-case valid species succeeds and is stored/returned lowercase
    resp = client.post("/api/animals", json={"name": "Rex", "species": "Cat"})
    assert resp.status_code == 201
    assert resp.json()["species"] == "cat"


def _first_sound_id(client) -> str:
    return str(client.get("/api/sounds").json()["items"][0]["id"])


@pytest.mark.integration
def test_feedback_issues_visitor_cookie(seeded_client):
    resp = seeded_client.post(
        f"/api/sounds/{_first_sound_id(seeded_client)}/feedback", json={"vote": "up"}
    )
    assert resp.status_code == 204
    cookie = resp.headers["set-cookie"]
    assert cookie.startswith("meowdb_visitor=")
    assert "HttpOnly" in cookie


@pytest.mark.integration
def test_feedback_repeat_vote_counts_once(seeded_client):
    sound_id = _first_sound_id(seeded_client)
    seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    assert seeded_client.get("/api/sounds").json()["items"][0]["upvote_count"] == 1


@pytest.mark.integration
def test_feedback_claimed_previous_cannot_remove_others_vote(seeded_client):
    sound_id = _first_sound_id(seeded_client)
    seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    seeded_client.cookies.clear()
    seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "down", "previous": "up"})
    data = seeded_client.get("/api/sounds").json()["items"][0]
    assert data["upvote_count"] == 1
    assert data["downvote_count"] == 1


@pytest.mark.integration
def test_feedback_forged_cookie_gets_new_visitor(seeded_client):
    sound_id = _first_sound_id(seeded_client)
    seeded_client.cookies.set("meowdb_visitor", "not-a-visitor-id")
    resp = seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"})
    assert "meowdb_visitor=" in resp.headers["set-cookie"]


@pytest.mark.integration
def test_play_over_limit_returns_429(seeded_client):
    sound_id = _first_sound_id(seeded_client)
    statuses = [seeded_client.post(f"/api/sounds/{sound_id}/play").status_code for _ in range(61)]
    assert statuses[:60] == [204] * 60
    assert statuses[60] == 429


@pytest.mark.integration
def test_feedback_over_limit_returns_429(seeded_client):
    sound_id = _first_sound_id(seeded_client)
    statuses = [
        seeded_client.post(f"/api/sounds/{sound_id}/feedback", json={"vote": "up"}).status_code
        for _ in range(31)
    ]
    assert statuses[:30] == [204] * 30
    assert statuses[30] == 429


@pytest.mark.integration
def test_list_sounds_unknown_sort_returns_400(client):
    resp = client.get("/api/sounds?sort=bogus")
    assert resp.status_code == 400


@pytest.mark.integration
def test_api_docs_disabled_off_localhost(tmp_dirs):
    with (
        patch("meowdb.api.app.DB_PATH", tmp_dirs["db"]),
        patch("meowdb.api.app.DATA_DIR", tmp_dirs["data"]),
        patch("meowdb.api.app.WAV_DIR", tmp_dirs["wav"]),
        patch("meowdb.api.app.MP3_DIR", tmp_dirs["mp3"]),
        patch("meowdb.api.app.STAGING_DIR", tmp_dirs["staging"]),
        patch("meowdb.api.app._STATIC_DIR", tmp_dirs["static"]),
        patch("meowdb.api.app._INDEX_HTML", tmp_dirs["static"] / "index.html"),
        patch("meowdb.api.app.IS_LOCALHOST", False),
        patch("meowdb.api.app.SESSION_SECRET", "test-secret-key"),
        TestClient(create_app()) as tc,
    ):
        for path in ("/docs", "/redoc", "/openapi.json"):
            resp = tc.get(path)
            assert "swagger" not in resp.text.lower()
            assert "redoc" not in resp.text.lower()
            assert '"openapi"' not in resp.text


@pytest.mark.integration
def test_api_docs_enabled_on_localhost(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").json()["info"]["title"] == "MeowDB"


@pytest.mark.integration
def test_security_headers_on_api_response(client):
    resp = client.get("/health")
    csp = resp.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in csp
    assert "nonce-" not in csp
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "microphone=(self)" in resp.headers["permissions-policy"]


@pytest.mark.integration
def test_spa_inline_scripts_carry_csp_nonce(client, tmp_dirs):
    (tmp_dirs["static"] / "index.html").write_text(
        '<script nonce="{{CSP_NONCE}}">window.__BOOTSTRAP__ = {{BOOTSTRAP_JSON}};</script>'
    )
    resp = client.get("/")
    match = re.search(r'nonce="([^"]+)"', resp.text)
    assert match is not None
    nonce = match.group(1)
    assert f"'nonce-{nonce}'" in resp.headers["content-security-policy"]
    assert (
        client.get("/").headers["content-security-policy"]
        != resp.headers["content-security-policy"]
    )


@pytest.mark.integration
def test_request_log_uses_cloudflare_address(client, caplog):
    with (
        patch("meowdb.api.middleware._client_ip", return_value="203.0.113.7"),
        caplog.at_level(logging.INFO, logger="meowdb.access"),
    ):
        client.get("/health")
    assert any(r.getMessage().startswith('203.0.113.7 "GET /health" 200') for r in caplog.records)


@pytest.mark.integration
def test_rate_limit_table_evicts_oldest_address_at_cap():
    import asyncio

    from types import SimpleNamespace

    from meowdb.api import limits

    limit = limits.RateLimit(limit=1, window=60)
    with patch("meowdb.api.limits._MAX_TRACKED", 3):
        for ip in ("a", "b", "c", "d"):
            with patch("meowdb.api.limits._client_ip", return_value=ip):
                asyncio.run(limit(SimpleNamespace()))  # type: ignore[arg-type]
    assert list(limit._hits) == ["b", "c", "d"]
