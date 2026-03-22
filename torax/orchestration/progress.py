# Copyright 2024 The TORAX Authors.

"""Simulation progress bar utility."""

from __future__ import annotations

import time
import sys
from typing import Optional


class ProgressBar:
    """A simple text-based progress bar for simulation loops.

    If tqdm is available, it can be used optionally.
    """

    def __init__(
        self,
        total: float,
        unit: str = "s",
        desc: str = "Simulation",
        enabled: bool = True,
    ):
        self.total = total
        self.unit = unit
        self.desc = desc
        self.enabled = enabled
        self.start_time = time.time()
        self.last_update = 0.0

    def update(self, current: float):
        """Update the progress bar with the current simulation time."""
        if not self.enabled:
            return

        now = time.time()
        # Update at most every 0.1 seconds to avoid overhead
        if now - self.last_update < 0.1 and current < self.total:
            return

        self.last_update = now
        pct = min(1.0, current / self.total) if self.total > 0 else 1.0
        bar_len = 30
        filled_len = int(bar_len * pct)
        bar = "=" * filled_len + "-" * (bar_len - filled_len)
        
        elapsed = now - self.start_time
        fps = current / (elapsed + 1e-9)
        remaining = (self.total - current) / (fps + 1e-9) if fps > 0 else 0
        
        eta_str = f"ETA: {remaining:5.1f}s" if remaining > 0 else "0.0s    "

        sys.stdout.write(
            f"\r{self.desc}: [{bar}] {pct*100:5.1f}% | "
            f"{current:6.3f}/{self.total:6.3f} {self.unit} | "
            f"{fps:6.3f} {self.unit}/s | {eta_str} "
        )
        sys.stdout.flush()

    def close(self):
        """Finish the progress bar."""
        if self.enabled:
            sys.stdout.write("\n")
            sys.stdout.flush()


def get_progress_bar(
    total: float,
    enabled: bool = True,
    desc: str = "Simulation",
) -> ProgressBar:
    """Returns a progress bar instance."""
    return ProgressBar(total=total, enabled=enabled, desc=desc)
