"""Compatibility entry point for the unified VLA-UAV model server.

This file is kept so the original clean closed-loop launch command continues
to work.  The FastAPI application now lives in ``model_server.py`` and shares
one Gemma runtime across clean inference, attack, and defense endpoints.
"""

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma.scripts.model_server import app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8787,
    )
