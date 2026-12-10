"""Universe loading and bulk bar fetching."""

import asyncio
import logging
from pathlib import Path

import pandas as pd

from pm_agent.broker.base import Broker
from pm_agent.risk.limits import load_us_etfs

log = logging.getLogger(__name__)


def _read_symbols(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text().splitlines():
        sym = line.split("#", 1)[0].strip().upper()
        if sym and sym not in out:
            out.append(sym)
    return out


def load_universe(cfg_dir: Path, allow_us_etfs: bool) -> list[str]:
    """S&P 100 tickers from ``sp100.txt``; US-domiciled ETFs (``us_etfs.txt``) are removed
    unless ``allow_us_etfs``. No ETFs are added in v1."""
    syms = _read_symbols(Path(cfg_dir) / "sp100.txt")
    if allow_us_etfs:
        return syms
    etfs = load_us_etfs(Path(cfg_dir))
    return [s for s in syms if s not in etfs]


async def fetch_bars(broker: Broker, symbols: list[str], days: int,
                     max_concurrency: int = 5) -> dict[str, pd.DataFrame]:
    """Daily bars for each symbol, at most ``max_concurrency`` requests in flight (IB
    historical-data pacing). A symbol that fails or returns nothing is logged and skipped."""
    sem = asyncio.Semaphore(max_concurrency)

    async def one(sym: str) -> tuple[str, pd.DataFrame | None]:
        async with sem:
            try:
                df = await broker.bars(sym, days)
            except Exception as e:  # noqa: BLE001 - one bad symbol must not sink the batch
                log.warning("bars failed for %s: %r", sym, e)
                return sym, None
        if df is None or df.empty:
            log.warning("no bars for %s", sym)
            return sym, None
        return sym, df

    results = await asyncio.gather(*(one(s) for s in symbols))
    return {s: df for s, df in results if df is not None}
