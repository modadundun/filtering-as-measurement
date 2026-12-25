import numpy as np


def metrics(truth, prediction):
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    bins = np.union1d(truth, prediction)
    a = np.bincount(np.searchsorted(bins, truth), minlength=len(bins))
    b = np.bincount(np.searchsorted(bins, prediction), minlength=len(bins))
    p = truth / truth.sum()
    positive = prediction[prediction > 0]
    q = positive / positive.sum()
    return {
        "AAE": float(np.abs(truth - prediction).mean()),
        "ARE": float((np.abs(truth - prediction) / truth).mean()),
        "WMRE": float(np.abs(a - b).sum() / ((a.sum() + b.sum()) / 2)),
        "Shannon_AE_natural": float(
            abs(-np.sum(p * np.log(p)) + np.sum(q * np.log(q)))
        ),
    }
