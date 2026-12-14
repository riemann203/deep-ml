import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []

    for epoch in range(n_clf):
        best = None
        smallest_error = float('inf')

        for feature_idx in range(n_features):
            for sample_idx in range(n_samples):
                threshold = X[sample_idx, feature_idx].item()
                p = 1
                stump = lambda x: p * (1.0 if x >= threshold else -1.0)
                error = sum(
                    w[idx] if stump(X[idx, feature_idx]) != y[idx]
                    else 0
                    for idx in range(n_samples)
                )
                if error > 0.5:
                    p = -1
                    error = 1.0 - error

                alpha = 0.5 * math.log((1.0 - error) / (error + 1e-10))

                if error < smallest_error:
                    smallest_error = error
                    best = {'polarity': p, 'threshold': threshold, 'feature_index': feature_idx, 'alpha': alpha}

        clfs.append(best)

        predictions = best['polarity'] * np.where(
            X[:, best['feature_index']] >= best['threshold'],
            1, -1
        )

        w *= np.exp(-best['alpha'] * y * predictions)
        w /= np.sum(w)

    return clfs
    