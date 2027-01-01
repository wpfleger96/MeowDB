from __future__ import annotations

import os
import shutil
import subprocess

from pathlib import Path
from unittest.mock import patch

import pytest

from meowdb.media import load_audio

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]


def test_load_audio_decodes_wav_to_16_bit(tmp_path: Path, silent_wav_bytes: bytes) -> None:
    src = tmp_path / "in.wav"
    src.write_bytes(silent_wav_bytes)

    audio = load_audio(src)

    assert audio.sample_width == 2
    assert len(audio) > 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.wav"]


def test_load_audio_stalled_input_times_out(tmp_path: Path) -> None:
    # A FIFO with no writer blocks ffmpeg's open forever, standing in for a hung decoder.
    fifo = tmp_path / "stalled.m4a"
    os.mkfifo(fifo)

    with (
        patch("meowdb.media.DECODE_TIMEOUT_SECONDS", 1),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        load_audio(fifo)

    assert [p.name for p in tmp_path.iterdir()] == ["stalled.m4a"]


def test_load_audio_pcm_wav_reads_without_ffmpeg(tmp_path: Path, silent_wav_bytes: bytes) -> None:
    src = tmp_path / "in.wav"
    src.write_bytes(silent_wav_bytes)

    with patch("meowdb.media.subprocess.run", side_effect=AssertionError("ffmpeg called")):
        audio = load_audio(src)

    assert len(audio) > 0


def test_load_audio_spoofed_wav_goes_through_ffmpeg(tmp_path: Path) -> None:
    src = tmp_path / "fake.wav"
    src.write_bytes(b"not audio")

    with pytest.raises(subprocess.CalledProcessError):
        load_audio(src)


def test_load_audio_garbage_input_raises(tmp_path: Path) -> None:
    src = tmp_path / "bad.m4a"
    src.write_bytes(b"not audio")

    with pytest.raises(subprocess.CalledProcessError):
        load_audio(src)
