from __future__ import annotations

import subprocess
import tempfile

from pathlib import Path

from pydub import AudioSegment

# Uploaded media is untrusted, and pydub's own ffprobe/ffmpeg calls have no time limit,
# so a crafted file could hang a decoder indefinitely.
DECODE_TIMEOUT_SECONDS = 120


def load_audio(path: Path) -> AudioSegment:
    """Decode any audio or video file to 16-bit PCM with a bounded ffmpeg run."""
    with tempfile.NamedTemporaryFile(suffix=".wav", dir=path.parent) as wav:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-vn"]
            + ["-acodec", "pcm_s16le", "-f", "wav", wav.name],
            capture_output=True,
            timeout=DECODE_TIMEOUT_SECONDS,
            check=True,
        )
        return AudioSegment.from_wav(wav.name)
