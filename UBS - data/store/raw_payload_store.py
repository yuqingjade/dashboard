"""Filesystem-backed store for raw API payloads."""

from __future__ import annotations

import os


class RawPayloadStore:
    def __init__(self, base_dir: str = "./raw_payloads") -> None:
        self._base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)

    def put(self, category: str, record_id: str, payload: str) -> str:
        """Write payload to {base_dir}/{category}/{record_id}.json and return the path."""
        category_dir = os.path.join(self._base_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        path = os.path.join(category_dir, f"{record_id}.json")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(payload)
        return path

    def get(self, raw_payload_ref: str) -> str:
        """Read and return the payload at raw_payload_ref; raises FileNotFoundError if missing."""
        if not os.path.exists(raw_payload_ref):
            raise FileNotFoundError(f"No payload found at: {raw_payload_ref}")
        with open(raw_payload_ref, encoding="utf-8", newline="") as f:
            return f.read()
