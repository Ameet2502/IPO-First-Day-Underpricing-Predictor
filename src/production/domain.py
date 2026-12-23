"""Is this deal inside the model's experience?

Two checks, both reported with every prediction:

1. Range check, per continuous feature. A value beyond the training min/max
   is CAUTION; beyond it by more than `range_tolerance` of the training range
   is OUT_OF_DOMAIN. Binary features are not range-checked.
2. Nearest-neighbour check. The deal's distance to its closest training deal,
   on standardised features with every feature weighted equally, is compared
   with how far training deals sit from each other (each one's distance to
   its nearest OTHER training deal). Above the chosen quantile of those
   distances is CAUTION; above `ood_nn_multiple_of_max` x the largest is
   OUT_OF_DOMAIN.

Equal weights are deliberate. The GP's own length-scales switch four of six
features off, but those estimates come from 28 deals and are unstable, so the
domain check does not trust them: extrapolating in a feature the GP ignores
is still extrapolating.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVELS = ("IN_DOMAIN", "CAUTION", "OUT_OF_DOMAIN")
BINARY = {"is_tech", "vc_backed"}


def _worse(a: str, b: str) -> str:
    return a if LEVELS.index(a) >= LEVELS.index(b) else b


@dataclass
class DomainChecker:
    features: list[str]
    mins: dict
    maxs: dict
    means: dict
    stds: dict
    train_nn: list[float]
    range_tolerance: float
    caution_nn_quantile: float
    ood_nn_multiple_of_max: float

    @classmethod
    def fit(cls, X: pd.DataFrame, cfg_domain: dict) -> "DomainChecker":
        X = X.astype(float)
        means = X.mean().to_dict()
        stds = X.std(ddof=0).replace(0, 1.0).to_dict()
        Z = ((X - pd.Series(means)) / pd.Series(stds)).to_numpy()
        d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return cls(
            features=list(X.columns), mins=X.min().to_dict(), maxs=X.max().to_dict(),
            means=means, stds=stds, train_nn=[float(v) for v in d.min(axis=1)],
            range_tolerance=float(cfg_domain["range_tolerance"]),
            caution_nn_quantile=float(cfg_domain["caution_nn_quantile"]),
            ood_nn_multiple_of_max=float(cfg_domain["ood_nn_multiple_of_max"]),
        )

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "DomainChecker":
        return cls(**d)

    def standardise(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features].astype(float)
        return ((X - pd.Series(self.means)) / pd.Series(self.stds)).to_numpy()

    def check(self, x: pd.DataFrame, X_train: pd.DataFrame, train_tickers: list[str]) -> dict:
        level = "IN_DOMAIN"
        flags = []
        row = x.iloc[0]
        for f in self.features:
            if f in BINARY:
                continue
            v, lo, hi = float(row[f]), self.mins[f], self.maxs[f]
            span = max(hi - lo, 1e-12)
            if v < lo or v > hi:
                gap = (lo - v) if v < lo else (v - hi)
                lvl = "OUT_OF_DOMAIN" if gap > self.range_tolerance * span else "CAUTION"
                side = "below" if v < lo else "above"
                flags.append({"feature": f, "value": v, "train_min": lo, "train_max": hi,
                              "level": lvl, "note": f"{f} is {side} every training deal"})
                level = _worse(level, lvl)

        z = self.standardise(x)[0]
        Zt = self.standardise(X_train)
        dists = np.sqrt(((Zt - z) ** 2).sum(axis=1))
        i = int(np.argmin(dists))
        nn = float(dists[i])
        q = float(np.quantile(self.train_nn, self.caution_nn_quantile))
        mx = float(max(self.train_nn))
        if nn > self.ood_nn_multiple_of_max * mx:
            nn_level = "OUT_OF_DOMAIN"
        elif nn > q:
            nn_level = "CAUTION"
        else:
            nn_level = "IN_DOMAIN"
        level = _worse(level, nn_level)
        return {
            "level": level,
            "range_flags": flags,
            "nearest_training_deal": train_tickers[i],
            "nn_distance": round(nn, 3),
            "nn_caution_threshold": round(q, 3),
            "nn_ood_threshold": round(self.ood_nn_multiple_of_max * mx, 3),
            "nn_level": nn_level,
        }
