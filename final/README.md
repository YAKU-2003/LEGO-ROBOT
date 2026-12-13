# ME193 Final: Arthur, an LLM robot brain over MQTT

Send a plain-English command over MQTT. A small language model running on your own hardware
turns it into a plan of robot "skills", the robot runs the plan, and it replies over MQTT if asked.

It runs on two bodies:

| Body | Where the LLM runs | Model | What's real |
|---|---|---|---|
| **Arduino UNO Q** | on the board | Qwen2.5-0.5B | the 8×13 LED matrix (IMU and motors are simulated) |
| **Arthur**, a Sphero BOLT | on a laptop | Qwen2.5-1.5B | driving, IMU, LEDs, touch reactions, voice, finding Lenny by camera |

There is also a simulated robot, so you can try everything without hardware.

```
you ──MQTT──► ME193/q/<name>/cmd ──► agent.py (queue, status, plan checks)
                                        │
                                  llm_planner.py ──► llama-server (Qwen2.5)
                                        │  JSON plan, forced valid by a grammar
                     robot.py (sim) · unoq_robot.py · sphero_robot.py + lenny_mission.py
                                        │
you ◄──MQTT── the topic you named, or ME193/q/<name>/reply
```

## Quick start (simulated robot, Windows)
1. Download llama.cpp for Windows (CPU) from https://github.com/ggml-org/llama.cpp/releases
   (`llama-b13059-bin-win-cpu-x64.zip`) and unzip it here as `llama-b13059-bin-win-cpu-x64/`.
   For another build, change `LLAMA_DIR` in `llm_planner.py`.
2. Download the models into `models/`:
   - https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF → `qwen2.5-1.5b-instruct-q4_k_m.gguf` (default)
   - https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF → `qwen2.5-0.5b-instruct-q4_k_m.gguf`
3. Install and run:
```powershell
pip install -r requirements.txt
python agent.py --robot sim --mute --name yash
```
4. In a second terminal, send commands:
```powershell
python send_cmd.py "Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done"
python send_cmd.py /status
```

The class server is `ws://test.mosquitto.org:8080`. If it's down, start the agent with
`--broker broker.hivemq.com --port 8000`.

## Arthur (Sphero BOLT)
```powershell
pip install -r requirements-sphero.txt
python agent.py --robot sphero --voice windows --name yash           # add --lenny for the camera
```
- Put your robot's name in `BOLT_NAME` in `pluto_src/arthur_fast.py`. `python connect_test.py` checks the connection.
- `--lenny` opens the overhead camera window. Lenny is a yellow ball and Arthur glows red.
- **Voice:** `--voice windows` uses the built-in voice. `--voice clone` uses a voice cloned from a recording you put in
  `voice_ref/my_voice.wav`, with Chatterbox in a separate Python 3.11 environment called `.venv-voice`.
  Only clone your own voice, or one you have permission to use. My recordings are not in this repo.
- `pluto_src/` is code from my earlier Sphero project: fast Bluetooth driving, colour tracking, A* and the Lenny states.

## Arduino UNO Q
1. Open `unoq-matrix-app/` in App Lab and run it. It draws the LED frames it is sent.
2. On the board's Linux side, put the llama.cpp ARM64 build and the 0.5B model in `~/llm` and `~/llm/models`.
3. Copy the `.py` files and `persona/` to the board, then:
```bash
pip install paho-mqtt requests msgpack
python3 agent.py --robot unoq --mute --name yash --model ~/llm/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```
The first start takes a couple of minutes while the model reads its instructions. After that, a command takes about 9 s.

## Topics
| Topic | Direction | What |
|---|---|---|
| `ME193/q/<name>/cmd` | in | a plain-English command, or `/status`, `/help`, `/stop`, `/say <exact words>` |
| `ME193/q/<name>/status` | out | JSON status, every 15 s and on every change |
| `ME193/q/<name>/reply` | out | default reply topic, plus the answer to `/status` |
| `ME193/q/<name>/log` | out | every command, plan, result and time taken |
| `ME193/q/<name>/llm`, `/model` | out | token counts, speeds, odds, and details of the loaded model |
| any topic named in the command | out | the reply that was asked for |

## Control page
```powershell
python -m http.server 8765 --bind 127.0.0.1
```
Open http://127.0.0.1:8765/control.html and set the broker and name in the Connection tab.

## Files
| File | What it does |
|---|---|
| `agent.py` | main program: MQTT, status, plan checks, running the steps |
| `llm_planner.py` | instructions, skill list, worked examples, grammar, and a simple backup parser |
| `robot.py`, `unoq_robot.py`, `sphero_robot.py` | the three bodies |
| `lenny_mission.py`, `pluto_src/` | finding Lenny: overhead camera, A*, state machine |
| `persona.py`, `persona/` | Arthur's personality (original lines) |
| `tts.py`, `voice_clone.py` | Arthur's voice |
| `control.html`, `mqtt_test.html` | web pages for sending commands and watching the model |
| `eval/` | the test commands and results for both models |
| `movie/` | the transformer explainer video and the code behind it |

## Model comparison
39 test commands that are not in the model's instructions (`eval/RESULTS.md`). These scores are from before the last
round of fixes; rerun them with `eval/run_eval.py`.

| Model | Model alone | With code checks | Median time |
|---|---|---|---|
| 0.5B, laptop | 69% | 87% | 0.9 s |
| 0.5B, UNO Q | 69% | 87% | 9.0 s |
| 1.5B, laptop | 92% | 95% | 1.7 s |

## Looking inside the transformer
`movie/real_transformer.py` loads the same `.gguf` file, runs Qwen2.5 layer by layer in PyTorch, and saves the real
attention and each layer's best guess. It picks the same token as llama.cpp 45 times out of 45.
```powershell
pip install torch numpy pillow imageio-ffmpeg
python movie/real_transformer.py
python movie/make_movie.py
```

Built with help from Claude (Anthropic).
