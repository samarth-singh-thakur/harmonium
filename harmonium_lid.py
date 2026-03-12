#!/usr/bin/env python3
"""
Mac lid-angle harmonium.

Uses the laptop's lid angle (when available from IOKit) as a bellows control and
computer keyboard keys as notes.

Dependencies:
  pip install numpy sounddevice pynput

Run:
  python3 harmonium_lid.py
"""

from __future__ import annotations

import plistlib
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Set

import numpy as np
import sounddevice as sd
from pynput import keyboard


NOTE_MAP = {
    "a": 261.63,  # C4
    "s": 293.66,  # D4
    "d": 329.63,  # E4
    "f": 349.23,  # F4
    "g": 392.00,  # G4
    "h": 440.00,  # A4
    "j": 493.88,  # B4
    "k": 523.25,  # C5
}


@dataclass
class SynthState:
    pressed: Set[str]
    volume: float
    running: bool = True


class LidAngleReader:
    """Reads lid angle from ioreg and normalizes to 0..1."""

    CANDIDATE_KEYS = (
        "LidAngle",
        "LaptopLidAngle",
        "AppleHIDLaptopLidAngle",
        "clamshellAngle",
    )

    def __init__(self, min_angle: float = 10.0, max_angle: float = 120.0) -> None:
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.last_angle: Optional[float] = None

    def _query_ioreg(self) -> Optional[float]:
        try:
            raw = subprocess.check_output(
                [
                    "ioreg",
                    "-a",
                    "-r",
                    "-c",
                    "AppleEmbeddedHIDEventService",
                ],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            entries = plistlib.loads(raw)
        except Exception:
            return None

        for entry in entries:
            for key in self.CANDIDATE_KEYS:
                value = entry.get(key)
                if isinstance(value, (int, float)):
                    return float(value)
            props = entry.get("HIDEventServiceProperties")
            if isinstance(props, dict):
                for key in self.CANDIDATE_KEYS:
                    value = props.get(key)
                    if isinstance(value, (int, float)):
                        return float(value)
        return None

    def read_normalized(self) -> float:
        angle = self._query_ioreg()
        if angle is not None:
            self.last_angle = angle

        if self.last_angle is None:
            # Fallback to a moderate bellows level if angle isn't exposed.
            return 0.45

        clipped = max(self.min_angle, min(self.max_angle, self.last_angle))
        return (clipped - self.min_angle) / (self.max_angle - self.min_angle)


class HarmoniumEngine:
    def __init__(self, samplerate: int = 48000):
        self.samplerate = samplerate
        self.state = SynthState(pressed=set(), volume=0.3)
        self.phase_by_note: Dict[str, float] = {k: 0.0 for k in NOTE_MAP}
        self.lock = threading.Lock()

    def callback(self, outdata, frames, _time_info, _status):
        t = np.arange(frames, dtype=np.float32)
        audio = np.zeros(frames, dtype=np.float32)

        with self.lock:
            active_keys = list(self.state.pressed)
            volume = self.state.volume

        if active_keys:
            for key in active_keys:
                freq = NOTE_MAP[key]
                phase = self.phase_by_note[key]
                omega = 2 * np.pi * freq / self.samplerate
                wave = np.sin(phase + omega * t)
                audio += wave
                self.phase_by_note[key] = (phase + omega * frames) % (2 * np.pi)

            audio /= max(1, len(active_keys))
            # Add a little harmonium-like color.
            audio = 0.7 * audio + 0.3 * np.sign(audio) * np.sqrt(np.abs(audio))
            audio *= (0.05 + 0.9 * volume)

        outdata[:, 0] = audio
        outdata[:, 1] = audio

    def set_volume(self, value: float) -> None:
        with self.lock:
            self.state.volume = max(0.0, min(1.0, value))

    def press_key(self, key: str) -> None:
        if key in NOTE_MAP:
            with self.lock:
                self.state.pressed.add(key)

    def release_key(self, key: str) -> None:
        if key in NOTE_MAP:
            with self.lock:
                self.state.pressed.discard(key)


def main() -> None:
    engine = HarmoniumEngine()
    reader = LidAngleReader()

    print("Mac Lid Harmonium")
    print("- Use keys: a s d f g h j k")
    print("- Lid angle controls volume (bellows)")
    print("- Press Esc or Ctrl+C to quit")

    def on_press(key):
        if key == keyboard.Key.esc:
            return False
        if hasattr(key, "char") and key.char:
            engine.press_key(key.char.lower())

    def on_release(key):
        if hasattr(key, "char") and key.char:
            engine.release_key(key.char.lower())

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    with sd.OutputStream(
        samplerate=engine.samplerate,
        channels=2,
        dtype="float32",
        callback=engine.callback,
        blocksize=512,
        latency="low",
    ):
        try:
            while listener.is_alive():
                engine.set_volume(reader.read_normalized())
                time.sleep(0.04)
        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()


if __name__ == "__main__":
    main()
