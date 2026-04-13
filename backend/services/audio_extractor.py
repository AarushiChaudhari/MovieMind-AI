"""
Audio Extractor Service
Video → Audio (WAV) → Text via SpeechRecognition
"""

import os
import tempfile
import speech_recognition as sr


def extract_text_from_video(video_path: str) -> str:
    """
    Extract audio from a video file and convert to text.
    Returns transcribed text string.
    """
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        raise ImportError("moviepy is required: pip install moviepy")

    recognizer = sr.Recognizer()

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.wav")

        # Extract audio from video
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            raise ValueError("No audio track found in the video file.")
        clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
        clip.close()

        # Split audio into chunks (handles long audio)
        text_parts = []
        with sr.AudioFile(audio_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            duration = source.DURATION
            chunk_size = 30  # seconds

            offset = 0
            while offset < duration:
                with sr.AudioFile(audio_path) as src:
                    audio_chunk = recognizer.record(
                        src, offset=offset, duration=min(chunk_size, duration - offset)
                    )
                try:
                    part = recognizer.recognize_google(audio_chunk)
                    text_parts.append(part)
                except sr.UnknownValueError:
                    pass  # Inaudible chunk
                except sr.RequestError as e:
                    raise RuntimeError(f"Speech recognition API error: {e}")
                offset += chunk_size

    return " ".join(text_parts).strip() or "Could not transcribe audio."
