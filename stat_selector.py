"""Per-feature statistic selection, as a scikit-learn transformer (own module so joblib workers can import it).

X layout: blocks of n_cols columns, one block per statistic, the means first
(mean | std | p10 | p50 | p90 for the 195 features). The means are always kept.
  rule="icc":   the other statistics of feature j are kept if icc[j] < threshold
                (concentrated features, icc >= threshold, get the mean only). icc is computed outside,
                from training songs only, without labels.
  rule="pcorr": statistic k of feature j is kept if |partial correlation(stat_kj, y | mean_j)| > threshold,
                computed on the songs passed to fit (the training songs of the current fold).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class StatSelector(BaseEstimator, TransformerMixin):
    def __init__(self, rule="pcorr", threshold=0.1, n_cols=195, icc=None):
        self.rule, self.threshold, self.n_cols, self.icc = rule, threshold, n_cols, icc

    def fit(self, X, y):
        n = self.n_cols
        n_blocks = X.shape[1] // n
        keep = np.zeros(X.shape[1], dtype=bool)
        keep[:n] = True
        if self.rule == "icc":
            extra = np.asarray(self.icc) < self.threshold
            for k in range(1, n_blocks):
                keep[k * n:(k + 1) * n] = extra
        elif self.rule == "pcorr":
            m = X[:, :n] - X[:, :n].mean(0)
            yc = y - y.mean()
            var_m = (m ** 2).sum(0)
            var_m[var_m == 0] = 1e-12
            ry = yc[:, None] - m * ((m * yc[:, None]).sum(0) / var_m)        # y residualised on each mean
            for k in range(1, n_blocks):
                s = X[:, k * n:(k + 1) * n]
                s = s - s.mean(0)
                rs = s - m * ((m * s).sum(0) / var_m)                        # stat residualised on its mean
                denom = np.sqrt((rs ** 2).sum(0) * (ry ** 2).sum(0))
                denom[denom == 0] = np.inf
                pc = (rs * ry).sum(0) / denom
                keep[k * n:(k + 1) * n] = np.abs(pc) > self.threshold
        else:
            raise ValueError(self.rule)
        self.keep_ = keep
        return self

    def transform(self, X):
        return X[:, self.keep_]
