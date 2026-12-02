"""Run the one-time database setup from a terminal (same as GET /api/admin/setup)."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.setup import run_setup  # noqa: E402

if __name__ == "__main__":
    print(asyncio.run(run_setup()))
