from __future__ import annotations

import subprocess
import tempfile
import wave

from pathlib import Path

from pydub import AudioSegment

# Uploaded media is untrusted, and pydub's own ffprobe/ffmpeg calls have no time limit,
# so a crafted file could hang a decoder indefinitely.
DECODE_TIMEOUT_SECONDS = 120


def load_audio(path: Path) -> AudioSegment:
    """Decode any audio or video file to 16-bit PCM with a bounded ffmpeg run.

    A 16-bit PCM WAV is read directly (no ffmpeg needed); anything else goes through ffmpeg.
    """
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path)) as wav:
                if wav.getsampwidth() == 2:
                    return AudioSegment(
                        wav.readframes(wav.getnframes()),
                        sample_width=2,
                        frame_rate=wav.getframerate(),
                        channels=wav.getnchannels(),
                    )
        except (wave.Error, EOFError):
            pass  # not plain 16-bit PCM: let ffmpeg decode it

    with tempfile.NamedTemporaryFile(suffix=".wav", dir=path.parent) as wav:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-vn"]
            + ["-acodec", "pcm_s16le", "-f", "wav", wav.name],
            capture_output=True,
            timeout=DECODE_TIMEOUT_SECONDS,
            check=True,
        )
        return AudioSegment.from_wav(wav.name)
