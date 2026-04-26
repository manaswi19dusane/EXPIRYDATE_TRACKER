"""
=============================================================
STEP 5 — VOICE ALERT  (Step G of the app workflow)
=============================================================
Purpose : Speak the expiry result aloud using offline TTS.
          Works without internet (pyttsx3 uses OS voice engine).

Engines :
  - pyttsx3   → Windows (SAPI5), Mac (NSSpeech), Linux (espeak)
  - gTTS      → online fallback (needs internet)
  - pygame    → plays saved MP3 in Streamlit environment

Future  : Hindi / Marathi via gTTS language codes (hi / mr)
=============================================================
"""

import os
import io
import logging
import threading
from pathlib import Path

log = logging.getLogger("voice_alert")


# ── Voice Engine ──────────────────────────────────────────

class VoiceAlert:
    """
    Step G — speak result text aloud.
    Tries offline pyttsx3 first, falls back to gTTS (online).
    """

    RATE      = 150     # words per minute (slower = clearer for elderly)
    VOLUME    = 1.0     # 0.0 – 1.0
    AUDIO_DIR = Path("assets/audio")

    def __init__(self, language: str = "en"):
        self.language = language
        self._engine  = None
        self._lock    = threading.Lock()
        self.AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────

    def speak(self, text: str, save_path: Path = None) -> Path | None:
        """
        Speak text. If save_path given, also saves MP3.
        Returns path to saved audio file (for Streamlit playback), or None.
        """
        log.info(f"Voice: {text!r}")
        audio_path = None

        # Try offline TTS first
        if self._try_pyttsx3(text):
            return None         # played live, no file needed

        # Fallback: gTTS (online)
        audio_path = self._try_gtts(text, save_path)
        return audio_path

    def speak_result(self, status: str, message: str,
                     product: str = "") -> Path | None:
        """
        Convenience wrapper — speak expiry result message.
        Returns saved audio path for Streamlit <audio> widget.
        """
        save_path = self.AUDIO_DIR / "last_result.mp3"
        return self.speak(message, save_path=save_path)

    def speak_async(self, text: str):
        """Speak in background thread — don't block UI."""
        t = threading.Thread(target=self.speak, args=(text,), daemon=True)
        t.start()

    # ── pyttsx3 (offline) ────────────────────────────────

    def _try_pyttsx3(self, text: str) -> bool:
        try:
            import pyttsx3
            with self._lock:
                if self._engine is None:
                    self._engine = pyttsx3.init()
                    self._engine.setProperty("rate",   self.RATE)
                    self._engine.setProperty("volume", self.VOLUME)
                    # Try to set a clear voice
                    voices = self._engine.getProperty("voices")
                    if voices:
                        # Prefer female voice (often clearer on Indian TTS)
                        for v in voices:
                            if "female" in v.name.lower() or "zira" in v.name.lower():
                                self._engine.setProperty("voice", v.id)
                                break

                self._engine.say(text)
                self._engine.runAndWait()
            return True
        except Exception as e:
            log.warning(f"pyttsx3 failed: {e}")
            return False

    # ── gTTS (online fallback) ────────────────────────────

    def _try_gtts(self, text: str, save_path: Path = None) -> Path | None:
        try:
            from gtts import gTTS
            lang = self._lang_code()
            tts  = gTTS(text=text, lang=lang, slow=False)

            path = save_path or (self.AUDIO_DIR / "temp_tts.mp3")
            tts.save(str(path))
            log.info(f"gTTS saved → {path}")

            # Try to play it
            self._play_mp3(path)
            return path

        except Exception as e:
            log.warning(f"gTTS failed: {e}")
            return None

    def _play_mp3(self, path: Path):
        """Play MP3 file using platform audio."""
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()
        except Exception:
            # Last resort: OS command
            if os.name == "nt":         # Windows
                os.system(f'start "" "{path}"')
            elif os.uname().sysname == "Darwin":  # Mac
                os.system(f'afplay "{path}"')
            else:                        # Linux
                os.system(f'mpg123 "{path}" 2>/dev/null || aplay "{path}" 2>/dev/null')

    def _lang_code(self) -> str:
        """Map language name to gTTS code."""
        return {"en": "en", "hi": "hi", "mr": "mr"}.get(self.language, "en")

    # ── Multi-language support ────────────────────────────

    def set_language(self, lang: str):
        """
        Switch voice language.
        'en' = English, 'hi' = Hindi, 'mr' = Marathi
        """
        self.language = lang
        self._engine  = None    # reinit engine for new language

    def get_message(self, status: str, product: str,
                    days: int, language: str = "en") -> str:
        """
        Return voice message in the requested language.
        Hindi / Marathi messages for rural accessibility.
        """
        abs_days = abs(days)
        msgs = {
            "en": {
                "SAFE"       : f"{product} is safe to use. {days} days remaining.",
                "NEAR_EXPIRY": f"Caution! {product} expires in {days} days. Use it soon.",
                "EXPIRED"    : f"Warning! {product} has expired {abs_days} days ago. Do not use.",
                "UNKNOWN"    : "Could not read expiry date. Please scan again.",
            },
            "hi": {
                "SAFE"       : f"{product} उपयोग के लिए सुरक्षित है। {days} दिन बाकी हैं।",
                "NEAR_EXPIRY": f"सावधान! {product} {days} दिनों में समाप्त हो जाएगा।",
                "EXPIRED"    : f"चेतावनी! {product} {abs_days} दिन पहले समाप्त हो गया। उपयोग न करें।",
                "UNKNOWN"    : "समाप्ति तिथि नहीं पढ़ सकते। फिर से स्कैन करें।",
            },
            "mr": {
                "SAFE"       : f"{product} वापरण्यासाठी सुरक्षित आहे। {days} दिवस शिल्लक आहेत।",
                "NEAR_EXPIRY": f"सावधान! {product} {days} दिवसांत संपेल। लवकर वापरा।",
                "EXPIRED"    : f"इशारा! {product} {abs_days} दिवसांपूर्वी संपले. वापरू नका.",
                "UNKNOWN"    : "एक्सपायरी तारीख वाचता येत नाही. पुन्हा स्कॅन करा.",
            },
        }
        lang_msgs = msgs.get(language, msgs["en"])
        return lang_msgs.get(status, lang_msgs["UNKNOWN"])


# ── CLI test ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  STEP 5 — VOICE ALERT TEST")
    print("="*55)

    alert = VoiceAlert(language="en")

    tests = [
        ("SAFE",        "Amul Milk is safe to use. 120 days remaining."),
        ("NEAR_EXPIRY", "Caution! Britannia Bread expires in 7 days. Use soon."),
        ("EXPIRED",     "Warning! MDH Masala expired 45 days ago. Do not use."),
    ]

    for status, msg in tests:
        print(f"\n  [{status}] Speaking: {msg}")
        audio = alert.speak(msg)
        if audio:
            print(f"  Audio saved → {audio}")

    # Test Hindi
    print("\n  [HINDI] Testing multilingual support...")
    hi_msg = alert.get_message("EXPIRED", "Amul दूध", 30, language="hi")
    print(f"  Message: {hi_msg}")
    alert.speak(hi_msg)

    print("\n  Next step → python app.py   (launches the Streamlit app)")
