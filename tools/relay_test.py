"""Relais von Hand testen: schaltet 3x für je 2 Sekunden ein.

    python tools/relay_test.py --pin 17
"""
import argparse
import time

from gpiozero import OutputDevice

ap = argparse.ArgumentParser()
ap.add_argument("--pin", type=int, default=17)
ap.add_argument("--active-low", action="store_true")
args = ap.parse_args()

relay = OutputDevice(args.pin, active_high=not args.active_low, initial_value=False)
for i in range(3):
    print(f"{i + 1}: AN (Klappe frei)")
    relay.on()
    time.sleep(2)
    print(f"{i + 1}: AUS (Klappe gesperrt)")
    relay.off()
    time.sleep(2)
relay.close()
