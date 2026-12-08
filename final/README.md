# ME193 Final: an LLM robot brain over MQTT

Send a plain-English command over MQTT and a local LLM (running in llama.cpp)
turns it into a plan of robot "skills". The robot runs the plan and replies over
MQTT if asked to.

```
prof ──MQTT ws://test.mosquitto.org:8080──► ME193/q/yash/cmd
                                              │
                                   agent.py (queue + status)
                                              │
                        llm_planner.py ──► llama-server (Qwen2.5, GGUF, CPU)
                                              │  JSON plan, forced by a JSON schema
                                        robot.py skills
             led_text · led_icon · led_clear · get_yaw/pitch/roll · turn · move · stop · wait · mqtt_send
```

## Topics
| Topic | Direction | What |
|---|---|---|
| `ME193/q/yash/cmd` | in | plain-English command, or `/status`, `/help`, `/stop` |
| `ME193/q/yash/status` | out | JSON status (retained, every 15 s, and on every change). Any non-JSON message published here also triggers a status update |
| `ME193/q/yash/reply` | out | default reply topic, plus the answer to `/status` |
| `ME193/q/yash/log` | out | every command, the LLM's plan, results and latency |
| any topic named in the command (e.g. `fred`) | out | replies the command asked for |

## Setup (not in git: large files)
1. Download llama.cpp for Windows (CPU) from https://github.com/ggml-org/llama.cpp/releases
   (`llama-b13059-bin-win-cpu-x64.zip`) and unzip it here as `llama-b13059-bin-win-cpu-x64/`.
   For a different build, change `LLAMA_DIR` in `llm_planner.py`.
2. Download the models into `models/`:
   - https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF → `qwen2.5-1.5b-instruct-q4_k_m.gguf` (default)
   - https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF → `qwen2.5-0.5b-instruct-q4_k_m.gguf`
3. `pip install paho-mqtt requests`

## Run
```powershell
python agent.py
```
In a second terminal, act as the professor:
```powershell
python send_cmd.py "Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done"
python send_cmd.py /status
python send_cmd.py "what is your yaw? tell me on topic fred"
```
Use a different model with `python agent.py --model models\qwen2.5-0.5b-instruct-q4_k_m.gguf`.

## How it works
1. **agent.py** subscribes to the command topic and puts commands in a queue. It answers `/status` straight away, even while the LLM is busy.
2. **llm_planner.py** starts `llama-server` and sends it a system prompt (the tool list and rules), 6 worked examples, and the command.
   A **JSON schema** is passed as `response_format`, so llama.cpp's grammar-constrained decoding
   makes it impossible for the model to produce invalid JSON or a tool that doesn't exist.
3. The plan is run step by step. Sensor values are put into placeholders such as `{yaw}` in `mqtt_send` messages.
4. If the LLM fails, a regex **fallback parser** keeps the basics working.

The robot is currently **simulated** (`robot.py`): an 8×13 LED matrix drawn in the terminal and a fake IMU.
Each skill is one method, so moving to the UNO Q means replacing the method bodies with Bridge calls.
