from __future__ import annotations

import copy

import click

from meowdb.config import HOST, PORT


@click.command()
@click.option("--host", default=HOST, show_default=True, help="Bind address.")
@click.option("--port", default=PORT, show_default=True, type=int, help="Port number.")
@click.option("--reload", is_flag=True, default=False, help="Enable auto-reload for development.")
def serve(host: str, port: int, reload: bool) -> None:
    """Start the MeowDB web server."""
    import uvicorn

    from uvicorn.config import LOGGING_CONFIG

    # MeowDB's own loggers at INFO through uvicorn's handler. uvicorn's access log is
    # off: it sees only the tunnel's address, and meowdb.access logs the real one.
    log_config = copy.deepcopy(LOGGING_CONFIG)
    log_config["loggers"]["meowdb"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    uvicorn.run(
        "meowdb.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        log_config=log_config,
        access_log=False,
    )
