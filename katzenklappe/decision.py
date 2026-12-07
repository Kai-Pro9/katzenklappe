"""Entscheidungslogik: Soll die Klappe offen sein?

Reine Logik ohne Hardware-Abhängigkeiten, damit sie sich gut testen lässt.

Grundsätze (fail-safe):
  * Standardzustand ist GESCHLOSSEN (Relais aus).
  * Geöffnet wird nur, wenn in mehreren Bildern hintereinander eine der
    erlaubten Katzen sicher erkannt wurde UND in diesen Bildern keine Beute
    zu sehen war.
  * Beute in irgendeinem Bild -> sofort schließen + Sperrzeit.
  * Sicher erkannte fremde Katze -> sofort schließen.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable


@dataclass(frozen=True)
class CatObservation:
    """Eine im Bild gefundene Katze."""

    identity: str  # Klassenname aus dem Identitäts-Modell, z.B. "minka" oder "fremd"
    identity_conf: float  # 0..1
    prey_prob: float  # 0..1, Wahrscheinlichkeit für "Beute im Maul"
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # x1, y1, x2, y2


class Event(str, Enum):
    OPENED = "geoeffnet"
    CLOSED = "geschlossen"
    PREY = "beute_erkannt"
    FOREIGN = "fremde_katze"


@dataclass
class DecisionConfig:
    min_identity_conf: float = 0.85
    prey_block_threshold: float = 0.5  # ab hier: Beute -> Sperre
    prey_clear_threshold: float = 0.2  # nur darunter zählt ein Bild als "sauber"
    frames_required: int = 3
    window_s: float = 2.0
    open_duration_s: float = 8.0
    prey_lockout_s: float = 300.0
    foreign_report_interval_s: float = 60.0


@dataclass
class Decision:
    open: bool
    events: list[Event] = field(default_factory=list)
    reason: str = ""


class DecisionEngine:
    def __init__(
        self,
        cfg: DecisionConfig,
        allowed_cats: Iterable[str],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.allowed = set(allowed_cats)
        self.clock = clock
        self._history: deque[tuple[float, tuple[CatObservation, ...]]] = deque()
        self._open_until = 0.0
        self._lockout_until = 0.0
        self._last_foreign_report = float("-inf")
        self._was_open = False

    # --- Bewertung einzelner Bilder ---------------------------------------
    def _is_good(self, obs: CatObservation) -> bool:
        return (
            obs.identity in self.allowed
            and obs.identity_conf >= self.cfg.min_identity_conf
            and obs.prey_prob < self.cfg.prey_clear_threshold
        )

    def _is_foreign(self, obs: CatObservation) -> bool:
        return (
            obs.identity not in self.allowed
            and obs.identity_conf >= self.cfg.min_identity_conf
        )

    def _frame_good(self, frame: tuple[CatObservation, ...]) -> bool:
        # Alle Katzen im Bild müssen "gut" sein - eine fremde Katze direkt
        # neben unserer darf nicht mit hineinschlüpfen.
        return bool(frame) and all(self._is_good(o) for o in frame)

    def _frame_foreign(self, frame: tuple[CatObservation, ...]) -> bool:
        return any(self._is_foreign(o) for o in frame)

    # --- Hauptfunktion ----------------------------------------------------
    def update(
        self, observations: Iterable[CatObservation], now: float | None = None
    ) -> Decision:
        now = self.clock() if now is None else now
        frame = tuple(observations)
        events: list[Event] = []

        if frame:
            self._history.append((now, frame))
        while self._history and now - self._history[0][0] > self.cfg.window_s:
            self._history.popleft()

        # 1) Beute -> sofort zu, Sperrzeit (wird bei weiterer Beute verlängert)
        max_prey = max((o.prey_prob for o in frame), default=0.0)
        if max_prey >= self.cfg.prey_block_threshold:
            if now >= self._lockout_until:
                events.append(Event.PREY)
            self._lockout_until = now + self.cfg.prey_lockout_s
            self._open_until = 0.0
        if now < self._lockout_until:
            rest = self._lockout_until - now
            return self._finish(False, events, f"Beute-Sperre aktiv ({rest:.0f} s)")

        # 2) Fremde Katze im aktuellen Bild -> sofort zu
        if self._frame_foreign(frame):
            self._open_until = 0.0
            foreign_frames = sum(1 for _, f in self._history if self._frame_foreign(f))
            if (
                foreign_frames >= self.cfg.frames_required
                and now - self._last_foreign_report >= self.cfg.foreign_report_interval_s
            ):
                events.append(Event.FOREIGN)
                self._last_foreign_report = now
            return self._finish(False, events, "fremde Katze")

        # 3) Eigene Katze ohne Beute in genügend Bildern -> öffnen/verlängern
        good_frames = sum(1 for _, f in self._history if self._frame_good(f))
        if self._frame_good(frame) and good_frames >= self.cfg.frames_required:
            self._open_until = now + self.cfg.open_duration_s
            names = ", ".join(sorted({o.identity for o in frame}))
            return self._finish(True, events, f"erkannt: {names}")

        if now < self._open_until:
            return self._finish(True, events, "Nachlaufzeit")
        return self._finish(False, events, "keine Freigabe")

    def _finish(self, is_open: bool, events: list[Event], reason: str) -> Decision:
        if is_open and not self._was_open:
            events.append(Event.OPENED)
        elif not is_open and self._was_open:
            events.append(Event.CLOSED)
        self._was_open = is_open
        return Decision(is_open, events, reason)
