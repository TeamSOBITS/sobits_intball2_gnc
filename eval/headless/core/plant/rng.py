"""Deterministic named RNG streams derived via SeedSequence + CRC32."""

from __future__ import annotations

import zlib

import numpy as np


class NamedRngStreams:
    """Provide independent, deterministic ``np.random.Generator`` streams by name.

    Each stream is seeded with ``np.random.SeedSequence(seed, spawn_key=(crc32(name),))``
    so enabling/disabling one feature or changing camera configuration never shifts
    the random sequence of any other stream.
    """

    def __init__(self, seed: int) -> None:
        self._seed = int(seed)
        self._streams: dict[str, np.random.Generator] = {}

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def stream_names(self) -> tuple[str, ...]:
        return tuple(self._streams.keys())

    @staticmethod
    def spawn_key_for(name: str) -> tuple[int]:
        return (int(zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF),)

    def get(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            seq = np.random.SeedSequence(self._seed, spawn_key=self.spawn_key_for(name))
            self._streams[name] = np.random.default_rng(seq)
        return self._streams[name]

    def reset(self) -> None:
        """Clear all cached streams so subsequent ``get()`` calls re-seed deterministically."""
        self._streams.clear()

    def __getitem__(self, name: str) -> np.random.Generator:
        return self.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._streams
