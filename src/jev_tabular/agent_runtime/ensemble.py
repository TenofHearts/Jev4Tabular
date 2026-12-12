import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge

from .models import fit, folds
from .submission import predict


class Blend:
    def __init__(self, recipe, X, y, meta, fitted=None):
        self.classes_ = meta["classes"]
        self.method = recipe.get("method", "average")
        self.weights = recipe.get("weights")
        self.models = (
            fitted if fitted is not None else [fit(r, X, y, meta) for r in recipe["members"]]
        )
        if self.method == "stack":
            # Nested out-of-fold features prevent the stacker seeing in-sample fits.
            width = len(self.models) * (len(self.classes_) or 1)
            features = np.empty((len(X), width))
            for a, b in folds(X, y, meta):
                models = [fit(r, X.iloc[a], y.iloc[a], meta) for r in recipe["members"]]
                features[b] = self.matrix(models, X.iloc[b]).reshape(len(b), -1)
            self.stack = (LogisticRegression() if self.classes_ else Ridge()).fit(features, y)

    def matrix(self, models, X):
        return np.stack([predict(m, X, self.classes_) for m in models], axis=1)

    def combine(self, X):
        p = self.matrix(self.models, X)
        if self.method == "stack":
            features = p.reshape(len(X), -1)
            if not self.classes_:
                return self.stack.predict(features)
            result = np.zeros((len(X), len(self.classes_)))
            result[:, [self.classes_.index(c) for c in self.stack.classes_]] = (
                self.stack.predict_proba(features)
            )
            return result
        if self.method == "logit":
            if not self.classes_:
                raise ValueError("Logit blending requires classification")
            return softmax(
                np.average(np.log(np.maximum(p, 1e-15)), axis=1, weights=self.weights), axis=1
            )
        if self.method == "rank":
            if not self.classes_:
                raise ValueError("Rank blending requires classification")
            # Rank classes within each row. Give more weight to members whose
            # ordering agrees with the ensemble, retaining probability magnitudes.
            ranks = rankdata(p, axis=2)
            consensus = np.average(ranks, axis=1, weights=self.weights, keepdims=True)
            agreement = 1 / (1 + np.abs(ranks - consensus).mean(axis=2))
            if self.weights is not None:
                agreement *= self.weights
            return (p * agreement[:, :, None]).sum(axis=1) / agreement.sum(axis=1, keepdims=True)
        return np.average(p, axis=1, weights=self.weights)

    def predict_proba(self, X):
        return self.combine(X)

    def predict(self, X):
        p = self.combine(X)
        return np.asarray(self.classes_)[p.argmax(1)] if self.classes_ else p
