"""Console entry points: ``muninn`` (web) and ``muninn-worker`` (queue worker)."""

from __future__ import annotations

import logging


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def web() -> None:
    """Serve the UI and the API (uvicorn, single process)."""
    import uvicorn

    from .app import create_app
    from .config import load_settings

    _configure_logging()
    settings = load_settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")


def worker() -> None:
    """Run the queue worker."""
    _configure_logging()
    from .worker import main as worker_main

    worker_main()
