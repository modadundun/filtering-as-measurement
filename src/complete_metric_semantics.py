import numpy as np

FIELDS = [
    "native_HH_F1_sqrtN_plus1_first_seen",
    "TK_F1_ln_first_seen",
    "TK_F1_log2_first_seen",
]


def scores(truth, prediction, order):
    answer = {}
    N = len(truth)
    truth_rank = np.argsort(-np.asarray(truth, dtype=np.float64)[order], kind="stable")
    prediction_rank = np.argsort(
        -np.asarray(prediction, dtype=np.float64)[order], kind="stable"
    )
    for field, K in [
        (FIELDS[0], int(np.sqrt(N)) + 1),
        (FIELDS[1], int(np.log(N))),
        (FIELDS[2], int(np.log2(N))),
    ]:
        a = set(truth_rank[:K])
        c = set(prediction_rank[:K])
        P = len(a & c) / K
        answer[field] = 2 * P * P / (P + P) if P else 0.0
    return answer
