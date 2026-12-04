"""Non-neural baselines.

1. :class:`PositionBaseline` - predicts that a candidate is a cause iff it is
   within ``k`` turns of the target (``k`` tuned on validation). In RECCON
   most causes are the target itself or the turn just before it, so this
   simple rule is surprisingly strong and is the bar any model must beat.
2. :class:`TfidfEmotionClassifier` / :class:`TfidfCauseClassifier` - TF-IDF
   bag-of-n-grams + logistic regression, i.e. a classic feature-based
   pipeline with no pre-training.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.preprocessing import EMOTIONS, PairExample


class PositionBaseline:
    """Rule: candidate is a cause iff ``distance <= k``."""

    def __init__(self, k: int = 0) -> None:
        self.k = k

    def fit(self, pairs: Sequence[PairExample], max_k: int = 5) -> "PositionBaseline":
        """Pick the ``k`` with the best cause F1 on ``pairs`` (use validation)."""
        y = [p.label for p in pairs]
        best = max(range(max_k + 1),
                   key=lambda k: f1_score(y, [int(p.distance <= k) for p in pairs]))
        self.k = best
        return self

    def predict(self, pairs: Sequence[PairExample]) -> List[int]:
        """Binary predictions."""
        return [int(p.distance <= self.k) for p in pairs]


class TfidfEmotionClassifier:
    """TF-IDF (word 1-2 grams) + logistic regression over the utterance."""

    def __init__(self, C: float = 2.0, seed: int = 42) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        # class_weight="balanced" counters the huge neutral/happiness majority.
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                      random_state=seed)

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfEmotionClassifier":
        self.clf.fit(self.vec.fit_transform(texts), labels)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, len(EMOTIONS))`` probability matrix."""
        probs = np.zeros((len(texts), len(EMOTIONS)))
        probs[:, self.clf.classes_] = self.clf.predict_proba(self.vec.transform(texts))
        return probs

    def predict(self, texts: Sequence[str]) -> List[int]:
        return self.predict_proba(texts).argmax(1).tolist()


class TfidfCauseClassifier:
    """TF-IDF of target and candidate + hand-made position features + LR."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        self.vec_t = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.vec_c = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                      random_state=seed)

    @staticmethod
    def _dense_features(pairs: Sequence[PairExample]) -> csr_matrix:
        """One-hot distance (0..4, 5+), same speaker, and emotion one-hot."""
        rows = []
        for p in pairs:
            dist = [0.0] * 6
            dist[min(p.distance, 5)] = 1.0
            emo = [float(p.emotion == e) for e in EMOTIONS]
            rows.append(dist + [float(p.same_speaker)] + emo)
        return csr_matrix(np.asarray(rows))

    def _features(self, pairs: Sequence[PairExample], fit: bool = False) -> csr_matrix:
        t = [p.target_text for p in pairs]
        c = [p.cand_text for p in pairs]
        if fit:
            xt, xc = self.vec_t.fit_transform(t), self.vec_c.fit_transform(c)
        else:
            xt, xc = self.vec_t.transform(t), self.vec_c.transform(c)
        return hstack([xt, xc, self._dense_features(pairs)]).tocsr()

    def fit(self, pairs: Sequence[PairExample]) -> "TfidfCauseClassifier":
        self.clf.fit(self._features(pairs, fit=True), [p.label for p in pairs])
        return self

    def predict_proba(self, pairs: Sequence[PairExample]) -> np.ndarray:
        """Probability that each candidate is a cause."""
        return self.clf.predict_proba(self._features(pairs))[:, 1]

    def predict(self, pairs: Sequence[PairExample], threshold: float = 0.5) -> List[int]:
        return (self.predict_proba(pairs) >= threshold).astype(int).tolist()
