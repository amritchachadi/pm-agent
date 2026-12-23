"""Write forecasts of downloaded open models as CSVs for ``pm_agent.research.forecast_eval``.

Research only: the agent never runs this. Run it with the models' own environment, from the
folder that holds ``closes.csv``, ``index.csv`` and ``weights/``:

    env/bin/python .../scripts/forecast_models.py chronos|ttm|fintext

How each model is fed is fixed in ``docs/research/2026-12-23-model-test-protocol.md``.
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

H, STEP, CONTEXT, YEAR = 20, 5, 512, 252
DEVICE = os.environ.get("MODEL_DEVICE", "cpu")


def origins(index: pd.DatetimeIndex, first: str) -> list[int]:
    start = index.searchsorted(pd.Timestamp(first))
    return list(range(start, len(index), STEP))


def save(name: str, index: pd.DatetimeIndex, rows: dict[int, np.ndarray], cols: list[str]) -> None:
    f = pd.DataFrame.from_dict({index[t]: v for t, v in rows.items()}, orient="index", columns=cols)
    f.stack().rename("value").rename_axis(["date", "symbol"]).to_csv(f"{name}.csv")
    print(name, f.shape, flush=True)


def chronos(closes: pd.DataFrame) -> None:
    from chronos import Chronos3Pipeline

    pipe = Chronos3Pipeline.from_pretrained("weights/chronos3mini", device_map="cpu")
    ret = np.log(closes).diff() * 100
    sq, vol = ret ** 2, np.sqrt((ret ** 2).rolling(20).mean() * YEAR)
    levels = np.array(pipe.quantiles)
    mid = int(np.abs(levels - 0.5).argmin())
    # Weights for the mean over quantiles: the probability each level stands for.
    edges = np.concatenate([[0], (levels[1:] + levels[:-1]) / 2, [1]])
    weight = np.diff(edges)
    first, second = {}, {}
    for t in origins(closes.index, "2025-01-16"):
        # One date per call: the model shares information between the series of a batch.
        def ctx(x: pd.DataFrame, t: int = t) -> list[np.ndarray]:
            a = x.iloc[max(0, t + 1 - CONTEXT):t + 1].to_numpy(np.float32)
            return list(a.T)

        out = pipe.predict(ctx(sq), H, aggregation="sum")
        q = np.stack([np.asarray(o).reshape(len(levels)) for o in out])
        first[t] = np.sqrt((q @ weight) / H * YEAR) / 100
        out = pipe.predict(ctx(vol), H)
        second[t] = np.array([np.asarray(o).reshape(len(levels), H)[mid, -1] for o in out]) / 100
    save("vol_chronos3", closes.index, first, list(closes))
    save("vol_chronos3_secondary", closes.index, second, list(closes))


def ttm(closes: pd.DataFrame) -> None:
    from tsfm_public import TinyTimeMixerForPrediction
    from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING

    model = TinyTimeMixerForPrediction.from_pretrained("weights/ttm").eval()
    vol = np.sqrt((np.log(closes).diff() ** 2).rolling(20).mean() * YEAR)
    token = next(v for k, v in DEFAULT_FREQUENCY_MAPPING.items() if k in ("D", "d"))
    rows = {}
    with torch.no_grad():
        for t in origins(closes.index, "2025-01-16"):
            x = torch.tensor(vol.iloc[t + 1 - CONTEXT:t + 1].to_numpy(np.float32).T)[..., None]
            out = model(past_values=x, freq_token=torch.full((len(x),), token))
            rows[t] = out.prediction_outputs[:, H - 1, 0].numpy()
    save("vol_ttm", closes.index, rows, list(closes))


def fintext(closes: pd.DataFrame) -> None:
    from chronos import ChronosPipeline

    pipe = ChronosPipeline.from_pretrained("weights/fintext", device_map=DEVICE)
    ret = closes.pct_change()
    ret = ret.drop(columns="^GSPC").sub(ret["^GSPC"], axis=0)
    rows = {}
    for t in origins(closes.index, "2024-01-02"):
        x = torch.tensor(ret.iloc[max(1, t + 1 - CONTEXT):t + 1].to_numpy(np.float32).T)
        torch.manual_seed(t)  # per date, so an interrupted run can be repeated exactly
        # Ten stocks at a time: all at once needs more memory than an 8 GB Mac has.
        rows[t] = np.concatenate([pipe.predict(c, H, num_samples=20).mean(1).sum(-1).numpy()
                                  for c in x.split(10)])
        if len(rows) % 10 == 0:
            save("rank_fintext", closes.index, rows, list(ret))
    save("rank_fintext", closes.index, rows, list(ret))


if __name__ == "__main__":
    prices = pd.read_csv("closes.csv", index_col=0, parse_dates=True)
    prices["^GSPC"] = pd.read_csv("index.csv", index_col=0, parse_dates=True)["^GSPC"]
    if len(sys.argv) > 2:  # smoke test: only the last few sessions
        cut = int(sys.argv[2])
        origins_all = origins
        origins = lambda i, first: origins_all(i, first)[:cut]  # noqa: E731
    {"chronos": chronos, "ttm": ttm, "fintext": fintext}[sys.argv[1]](prices)
