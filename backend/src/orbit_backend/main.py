"""FastAPI entrypoint and health check for ORBIT backend."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from orbit_backend import __version__


def create_app() -> FastAPI:
    app = FastAPI(
        title="ORBIT Backend",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "orbit-backend",
            "version": __version__,
            "python_version": platform.python_version(),
            "platform": sys.platform,
            "cwd": str(Path.cwd()),
        }

    return app


app = create_app()
