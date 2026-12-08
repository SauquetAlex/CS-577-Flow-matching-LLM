"""Bootstrap confidence intervals shared by the metrics."""

import numpy as np

N_BOOT = 1000
BOOT_SEED = 0


def bootstrap_ci(
    num,
    den=None,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = 0.05,
) -> dict:
    """``{"mean", "lo", "hi"}``: point estimate and percentile CI over rows.

    ``num`` is ``(n, ...)``. Without ``den`` the statistic is the mean over rows;
    with ``den`` ``(n,)`` it is ``sum(num) / sum(den)`` (a token-weighted ratio),
    and ``num`` must be 1-D. Rows are resampled with replacement.
    """
    num = np.asarray(num, dtype=np.float64)
    n = num.shape[0]
    if n == 0:
        nan = float("nan")
        return {"mean": nan, "lo": nan, "hi": nan}
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    if den is None:
        point, boots = num.mean(0), num[idx].mean(1)
    else:
        den = np.asarray(den, dtype=np.float64)
        point = num.sum() / den.sum()
        boots = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return {"mean": point.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def exp_ci(ci: dict) -> dict:
    """Map a log-scale CI (mean NLL) to the PPL scale."""
    return {k: float(np.exp(v)) for k, v in ci.items()}


def half_width(ci: dict) -> float:
    return (ci["hi"] - ci["lo"]) / 2
