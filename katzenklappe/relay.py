"""Relais-Ansteuerung. Relais AN = Klappe hat Strom = Freigabe."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class Relay:
    def unlock(self) -> None: ...
    def lock(self) -> None: ...
    def close(self) -> None:
        self.lock()

    def set(self, open_: bool) -> None:
        self.unlock() if open_ else self.lock()


class GpioRelay(Relay):
    def __init__(self, pin: int, active_high: bool = True) -> None:
        from gpiozero import OutputDevice

        # initial_value=False -> beim Start gesperrt
        self._dev = OutputDevice(pin, active_high=active_high, initial_value=False)

    def unlock(self) -> None:
        if not self._dev.value:
            self._dev.on()

    def lock(self) -> None:
        if self._dev.value:
            self._dev.off()

    def close(self) -> None:
        self.lock()
        self._dev.close()


class DummyRelay(Relay):
    """Zum Testen ohne Hardware: schreibt nur ins Log."""

    def __init__(self) -> None:
        self.state = False

    def unlock(self) -> None:
        if not self.state:
            log.info("[DUMMY-RELAIS] AN (Klappe frei)")
        self.state = True

    def lock(self) -> None:
        if self.state:
            log.info("[DUMMY-RELAIS] AUS (Klappe gesperrt)")
        self.state = False


def make_relay(cfg: dict) -> Relay:
    if cfg.get("backend", "gpio") == "dummy":
        return DummyRelay()
    return GpioRelay(int(cfg["pin"]), bool(cfg.get("active_high", True)))
