"""
connect_test.py - minimal Sphero BOLT connection check.

    python connect_test.py            # connect to SB-D2F0
    python connect_test.py SB-1234    # another BOLT

1. lists every Bluetooth device whose name starts with "SB-" (raw bleak scan)
2. connects to the named BOLT, turns its main light green, reads the battery
3. ALWAYS disconnects cleanly (a BOLT that is still connected stops advertising)
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pluto_src"))
import arthur_fast as af                     # noqa: E402  (Python 3.14 shim for spherov2)
from bleak import BleakScanner               # noqa: E402
from spherov2.sphero_edu import SpheroEduAPI  # noqa: E402
from spherov2.types import Color             # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else af.BOLT_NAME


async def raw_scan(seconds=6):
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    return sorted((d.name, d.address, adv.rssi) for d, adv in found.values()
                  if d.name and d.name.upper().startswith("SB-"))


print(f"1) scanning 6 s for Spheros (looking for {NAME})...")
spheros = asyncio.run(raw_scan())
for name, addr, rssi in spheros:
    print(f"   {name:10} {addr}  signal {rssi} dBm" + ("   <-- target" if name == NAME else ""))
if not any(n == NAME for n, _, _ in spheros):
    print(f"   {NAME} not advertising. Shake it, close the Sphero Edu app, or toggle laptop Bluetooth.")
    sys.exit(1)

print("2) connecting...")
t0 = time.time()
toy = af.find_named_bolt(NAME, attempts=1)
api = SpheroEduAPI(toy)
try:
    api.__enter__()
    print(f"   connected in {time.time() - t0:.1f}s")
    api.set_main_led(Color(0, 255, 0))
    try:
        from spherov2.commands.power import Power
        v = Power.get_battery_voltage(toy)
        print(f"   battery {v:.2f} V  (about 3.5 V = empty, 4.2 V = full)")
    except Exception as e:
        print(f"   battery read failed: {e!r}")
    time.sleep(1.5)
    api.set_main_led(Color(0, 0, 0))
    print("3) OK: Arthur's light flashed green")
finally:
    try:
        api.__exit__(None, None, None)
        print("   disconnected cleanly")
    except Exception as e:
        print(f"   disconnect error: {e!r}")
