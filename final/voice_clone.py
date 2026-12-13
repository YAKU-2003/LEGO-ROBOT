"""
voice_clone.py - Arthur's voice, cloned from YOUR OWN recording (Chatterbox, zero-shot).

Runs in the separate Python 3.11 environment (.venv-voice), because the voice model
needs older Python than the main agent:

    .venv-voice\\Scripts\\python.exe voice_clone.py samples        # make + play test lines
    .venv-voice\\Scripts\\python.exe voice_clone.py serve          # voice server for tts.py

Only clone a voice you have the right to use: your own, or a volunteer's with consent.
Chatterbox adds an inaudible watermark to everything it generates.
"""

import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("ARTHUR_VOICE_REF", os.path.join(HERE, "voice_ref", "my_voice.wav"))
OUT = os.path.join(HERE, "voice_samples")
PORT = 5002

# pitch shift in semitones (0 = your natural voice; e.g. 3-5 for a smaller, higher "little Arthur")
DEFAULT_SEMITONES = 0.0


def load_model():
    from chatterbox.tts import ChatterboxTTS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = ChatterboxTTS.from_pretrained(device=dev)
    print(f"[voice] Chatterbox loaded on {dev} in {time.time() - t0:.1f}s")
    return model


def synth(model, text, semitones=DEFAULT_SEMITONES, exaggeration=0.6, cfg_weight=0.4):
    """Text -> (audio float32 numpy, sample rate) in the cloned voice, pitched up."""
    wav = model.generate(text, audio_prompt_path=REF,
                         exaggeration=exaggeration, cfg_weight=cfg_weight)   # (1, n) tensor
    if semitones:
        wav = AF.pitch_shift(wav.cpu(), model.sr, n_steps=semitones)
    wav = wav.squeeze(0).cpu().numpy().astype(np.float32)
    peak = np.abs(wav).max() or 1.0
    return wav * (0.9 / peak), model.sr


def play(wav, sr):
    import winsound
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "arthur_say.wav")
    sf.write(path, wav, sr)
    winsound.PlaySound(path, winsound.SND_FILENAME)


def samples():
    os.makedirs(OUT, exist_ok=True)
    model = load_model()
    lines = ["Well. Didn't hear you come in.",
             "I'm a ball, mister. Ain't got legs for that.",
             "Lenny ran off again. That fool never stays put.",
             "Alright… I'm done. Can I rest now?"]
    st = float(os.environ.get("ARTHUR_PITCH", DEFAULT_SEMITONES))
    if True:
        for i, line in enumerate(lines):
            t0 = time.time()
            wav, sr = synth(model, line, semitones=st)
            name = os.path.join(OUT, f"clone_{i + 1}.wav")
            sf.write(name, wav, sr)
            print(f"{time.time() - t0:4.1f}s  {os.path.basename(name)}: {line}",
                  flush=True)
            play(wav, sr)
            time.sleep(0.4)


def serve():
    """Tiny local HTTP server: POST /say {"text": ...} -> speaks it (blocking until done)."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    model = load_model()
    lock = threading.Lock()
    semis = float(os.environ.get("ARTHUR_PITCH", DEFAULT_SEMITONES))
    synth(model, "Ready.", semitones=semis)          # warm-up

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            text = json.loads(self.rfile.read(n) or b"{}").get("text", "").strip()
            if text:
                with lock:
                    t0 = time.time()
                    wav, sr = synth(model, text, semitones=semis)
                    print(f"[voice] {time.time() - t0:.1f}s  {text}", flush=True)
                    play(wav, sr)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"arthur voice ready")

        def log_message(self, *a):
            pass

    print(f"[voice] serving on http://127.0.0.1:{PORT}  (pitch {semis:+.1f} semitones)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    {"samples": samples, "serve": serve}[sys.argv[1] if len(sys.argv) > 1 else "samples"]()
