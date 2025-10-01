import whisper
import pandas as pd
import os
import logging
from pathlib import Path
from typing import Union

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


class ASREngine:
    """Whisper ASR engine for speech-to-text with timestamps."""

    SUPPORTED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac", ".ogg"]

    def __init__(self, model_name: str = "base", device: str = None):
        """Load Whisper model. device: 'cpu', 'cuda', or None."""
        self.model_name = model_name
        self.device = device
        logging.info(f"Loading Whisper model ({model_name})...")
        self.model = whisper.load_model(model_name, device=device)
        logging.info("Model loaded.")

    def transcribe(self, audio_path: Union[str, Path], language: str = None, verbose: bool = False) -> pd.DataFrame:
        """Transcribe audio. Returns DataFrame with ['start','end','text'].""" 
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        if audio_path.suffix.lower() not in self.SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported format: {audio_path.suffix}")

        logging.info(f"Processing: {audio_path.name}")
        result = self.model.transcribe(str(audio_path), language=language)

        segments = result.get("segments", [])
        if not segments:
            logging.warning("No segments extracted.")
            return pd.DataFrame(columns=["start", "end", "text"])

        data = []
        for seg in segments:
            entry = {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg["text"].strip()
            }
            if verbose:
                logging.info(f"[{entry['start']:.2f}-{entry['end']:.2f}] {entry['text']}")
            data.append(entry)

        df = pd.DataFrame(data)
        logging.info(f"{len(df)} segments extracted.")
        return df

    def save_transcript(self, df: pd.DataFrame, output_path: Union[str, Path]):
        """Save transcript to JSON or CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ext = output_path.suffix.lower()
        if ext == ".json":
            df.to_json(output_path, orient="records", force_ascii=False, indent=2)
        elif ext == ".csv":
            df.to_csv(output_path, index=False)
        else:
            raise ValueError("Output must be JSON or CSV.")
        logging.info(f"Saved: {output_path}")

    def transcribe_and_save(self, audio_path: Union[str, Path], output_path: Union[str, Path],
                            language: str = None, verbose: bool = False) -> pd.DataFrame:
        """Transcribe audio and save output."""
        df = self.transcribe(audio_path, language=language, verbose=verbose)
        self.save_transcript(df, output_path)
        return df
