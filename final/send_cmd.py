"""
send_cmd.py - pretend to be the professor: send a command and print the replies.

  python send_cmd.py "Type Hi on the LED matrix and then send back on MQTT on topic fred message I am done"
  python send_cmd.py /status
  python send_cmd.py --listen fred --wait 40 "what is your yaw? tell me on topic fred"
"""

import argparse
import time
import uuid

import paho.mqtt.client as mqtt

ap = argparse.ArgumentParser()
ap.add_argument("command")
ap.add_argument("--name", default="yash")
ap.add_argument("--listen", action="append", default=["fred"],
                help="extra topic(s) to listen on for replies (default: fred)")
ap.add_argument("--wait", type=float, default=30, help="seconds to listen for replies")
ap.add_argument("--broker", default="test.mosquitto.org")
ap.add_argument("--port", type=int, default=8080)
args = ap.parse_args()

base = f"ME193/q/{args.name}"
c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"prof-{uuid.uuid4().hex[:6]}",
                transport="websockets")
t0 = time.time()


def on_connect(client, userdata, flags, rc, props=None):
    client.subscribe([(base + "/#", 0)] + [(t, 0) for t in args.listen])
    time.sleep(0.5)
    client.publish(base + "/cmd", args.command)
    print(f"[{0:5.1f}s] SENT  {base}/cmd: {args.command}")


def on_message(client, userdata, msg):
    if msg.topic.endswith("/cmd"):
        return
    print(f"[{time.time() - t0:5.1f}s] {msg.topic}: {msg.payload.decode(errors='replace')}")


c.on_connect, c.on_message = on_connect, on_message
c.connect(args.broker, args.port)
c.loop_start()
time.sleep(args.wait)
c.loop_stop()
