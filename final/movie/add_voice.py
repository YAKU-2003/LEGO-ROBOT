"""Put your recording on the silent explainer:  python movie/add_voice.py my_recording.m4a [start_offset_seconds]"""
import subprocess, sys
from pathlib import Path
import imageio_ffmpeg
here = Path(__file__).parent
if len(sys.argv) < 2: sys.exit(__doc__)
off = sys.argv[2] if len(sys.argv) > 2 else "0"
out = here / "transformer_explainer_voice.mp4"
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(here / "transformer_explainer.mp4"),
                "-itsoffset", off, "-i", sys.argv[1], "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                "-af", "loudnorm,apad", "-shortest", str(out)], check=True)
print("saved", out)
