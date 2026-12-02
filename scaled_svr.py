"""RBF SVR whose gamma scales with the number of features.

Kept in its own module (not in a script's __main__) so that parallel
GridSearchCV workers can import it.
"""
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


class ScaledGammaSVR(BaseEstimator, RegressorMixin):
    """Standardise, then RBF SVR with gamma = gamma_scale / n_features,
    so one grid works for feature sets of different sizes."""

    def __init__(self, C=1.0, gamma_scale=1.0, epsilon=0.1):
        self.C, self.gamma_scale, self.epsilon = C, gamma_scale, epsilon

    def fit(self, X, y):
        self.model_ = make_pipeline(
            StandardScaler(),
            SVR(C=self.C, gamma=self.gamma_scale / X.shape[1], epsilon=self.epsilon),
        ).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)
