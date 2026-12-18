
from pathlib import Path

from faster_whisper import WhisperModel


SUPPORTED_AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3"}

model = None


def validate_audio_file(audio_path):
    """Validate that the audio file exists, is non-empty, and has a supported extension."""
    if not audio_path or not str(audio_path).strip():
        raise ValueError("Please provide a valid audio file path.")

    path = Path(str(audio_path).strip())

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format '{ext or 'unknown'}'. Supported formats: {supported_list}."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path.name}")

    return path


def get_whisper_model():
    """Lazily load and cache the Whisper model on first audio transcription."""
    global model

    if model is None:
        print("\nLoading Whisper model...")
        model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
        )

    return model


def transcribe_audio(audio_path):
    """Validate and transcribe an audio file using faster-whisper."""
    path = validate_audio_file(audio_path)
    whisper_model = get_whisper_model()

    print("\nTranscribing audio...")

    try:
        segments, _info = whisper_model.transcribe(
            str(path),
            beam_size=5,
        )
        transcription = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text and segment.text.strip()
        )
    except Exception as error:
        raise RuntimeError(
            f"Failed to transcribe audio file '{path.name}': {error}"
        ) from error

    return transcription.strip()


if __name__ == "__main__":
    audio_path = input("Enter audio file path: ").strip().strip('"')
    text = transcribe_audio(audio_path)
    print("\n===== TRANSCRIBED TEXT =====")
    print(text)
