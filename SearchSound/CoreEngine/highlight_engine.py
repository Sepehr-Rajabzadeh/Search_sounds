import os
from pydub import AudioSegment
import logging

logger = logging.getLogger(__name__)


class HighlightEngine:
    """Extract audio segments."""

    def __init__(self, output_dir="outputs"):
        """Set output directory."""
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_segment(self, audio_path: str, start: float, end: float, output_name: str = None):
        """Extract audio from start to end (seconds). Adjusts out-of-range times."""
        try:
            audio = AudioSegment.from_file(audio_path)
            duration = audio.duration_seconds

            safe_start = max(0.0, float(start))
            safe_end = min(float(end), duration)

            if safe_start >= safe_end:
                logger.warning(
                    f"Invalid times after clipping: start={safe_start}, end={safe_end}, duration={duration}. Skipping."
                )
                return None

            start_ms = int(safe_start * 1000)
            end_ms = int(safe_end * 1000)
            segment = audio[start_ms:end_ms]

            if not output_name:
                base = os.path.splitext(os.path.basename(audio_path))[0]
                output_name = f"{base}_{int(safe_start)}-{int(safe_end)}.mp3"

            out_path = os.path.join(self.output_dir, output_name)
            segment.export(out_path, format="mp3")

            logger.info(f"Extracted segment {safe_start:.2f}-{safe_end:.2f}s -> {out_path}")
            return out_path

        except Exception as e:
            logger.exception(f"Error extracting segment: {e}")
            return None
