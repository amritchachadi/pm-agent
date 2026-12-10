"""``python -m pm_agent``: run the agent with the real IB broker, Telegram bot and Claude.

Paths default to the project root (``config/``, ``data/pm-agent.sqlite``, ``logs/``);
override with PM_AGENT_CONFIG, PM_AGENT_DB and PM_AGENT_LOG_DIR. Secrets come only from
``.env`` in the project root (see ``config.Secrets``). SIGINT/SIGTERM shut down
gracefully: approved executions drain (30 s), Telegram stops, IB disconnects.
"""

import asyncio
import os
import signal
from pathlib import Path

from pm_agent.app import ROOT, App, setup_logging


def _path(env: str, default: Path) -> Path:
    v = os.environ.get(env)
    return Path(v).expanduser() if v else default


async def _amain(app: App) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, app.stop)
    try:
        await app.run()
    finally:
        app.close()


def main() -> None:
    log_dir = _path("PM_AGENT_LOG_DIR", ROOT / "logs")
    setup_logging(log_dir, console=True)
    app = App(_path("PM_AGENT_CONFIG", ROOT / "config"),
              db_path=_path("PM_AGENT_DB", ROOT / "data" / "pm-agent.sqlite"),
              log_dir=log_dir)
    asyncio.run(_amain(app))


if __name__ == "__main__":
    main()
