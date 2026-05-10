"""Six-feature structural classifier for graph-family attribution (Phase 4 Experiment B).

Given a binary symmetric ``(n, n) uint8`` adjacency, extract a six-
dimensional feature vector

  ``[degree_mean, degree_var, clustering_coef, spectral_gap, density,
     mean_path_length]``

and apply a multinomial logistic-regression classifier trained on the
corpus's 100K labelled graphs to assign a family label (one of the six
in `docs/DESIGN.md` §Corpus design families) plus an "unrecognised" bucket for
low-confidence predictions.

The classifier is a deliberately *simple* baseline: it tests the
Phase 3 mechanistic conjecture (high-λ₂ samples are ER-like) without
introducing a black-box model whose accuracy could mask the underlying
signal. Cross-validation accuracy is the sanity check (see
``classifier_report.md``); below 70 % the technical note's §6.2
reframes as a measurement of family separability rather than a clean
attribution.

Implementation: pure JAX + optax (already deps via ``[model]``); no
``scikit-learn`` dependency is added. The multinomial logistic
regression is trained with full-batch Adam to convergence on the
standardised features; CV is hand-implemented stratified k-fold.
Persistence via :mod:`pickle` on a small :class:`ClassifierBundle`
(the resulting ``classifier.pkl`` is well under 1 KB).

`docs/DESIGN.md` §Corpus design backs the six families:
``er``, ``ba`` (Barabási-Albert), ``regular`` (k-regular),
``ws`` (Watts-Strogatz), ``knn_sphere``, ``edge_swap``.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import graph_verifier as gv
import jax
import jax.numpy as jnp
import numpy as np
import optax

# `docs/DESIGN.md` §Corpus design family IDs, in canonical order.
FAMILY_NAMES: tuple[str, ...] = (
    "er",
    "ba",
    "regular",
    "ws",
    "knn_sphere",
    "edge_swap",
)
N_FAMILIES: int = len(FAMILY_NAMES)
UNRECOGNISED_LABEL: str = "unrecognised"
UNRECOGNISED_THRESHOLD: float = 0.40
"""If the top class probability is below this, label the graph
``"unrecognised"`` rather than committing to a class."""

FEATURE_NAMES: tuple[str, ...] = (
    "degree_mean",
    "degree_var",
    "clustering_coef",
    "spectral_gap",
    "density",
    "mean_path_length",
)
N_FEATURES: int = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Feature extraction (pure numpy; no JAX in the per-graph path so the
# corpus pass parallelises trivially via Python-level concurrency).
# ---------------------------------------------------------------------------


def _clustering_coef_global(adj: np.ndarray) -> float:
    """Global clustering coefficient: 3 × triangles / (paths of length 2)."""
    a = adj.astype(np.int64)
    a2 = a @ a
    a3 = a2 @ a
    triangles = float(np.trace(a3) / 6.0)
    deg = a.sum(axis=1)
    triples = float(np.sum(deg * (deg - 1)) / 2.0)
    if triples <= 0.0:
        return 0.0
    return 3.0 * triangles / triples


def _spectral_gap_lambda2(adj: np.ndarray) -> float:
    """The Fiedler value λ₂ of the Laplacian. Verifier-computed for parity."""
    return float(gv.fiedler(adj))


def _mean_path_length(adj: np.ndarray) -> float:
    """Mean shortest-path length between *connected* vertex pairs.

    Disconnected pairs are excluded from the mean (rather than coded as
    ``+inf``); a graph with no connected pairs returns 0. BFS-equivalent
    repeated multiplication on the boolean adjacency.
    """
    n = adj.shape[0]
    inf = 10**6
    dist = np.full((n, n), inf, dtype=np.int64)
    np.fill_diagonal(dist, 0)
    dist[adj > 0] = 1
    a_bool = adj > 0
    reach = a_bool.copy()
    for cur in range(2, n):
        new_reach = (reach.astype(np.int64) @ a_bool.astype(np.int64)) > 0
        newly = new_reach & (dist > cur)
        dist[newly] = cur
        reach = reach | new_reach
        if np.all(reach | np.eye(n, dtype=bool)):
            break
    finite = dist[(dist < inf) & (dist > 0)]
    if finite.size == 0:
        return 0.0
    return float(np.mean(finite))


def extract_features(adj: np.ndarray) -> np.ndarray:
    """Extract the 6-d feature vector for a single graph.

    Args:
        adj: ``(n, n) uint8`` symmetric, zero-diagonal, binary.

    Returns:
        ``(6,) f32`` — the order matches :data:`FEATURE_NAMES`.
    """
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"expected square adjacency, got shape {adj.shape}")
    n = adj.shape[0]
    deg = adj.sum(axis=1).astype(np.int64)
    deg_mean = float(deg.mean())
    deg_var = float(deg.var(ddof=0))
    clust = _clustering_coef_global(adj)
    lam2 = _spectral_gap_lambda2(adj)
    n_edges = float(adj.sum() / 2.0)
    density = n_edges / (n * (n - 1) / 2.0) if n > 1 else 0.0
    mpl = _mean_path_length(adj)
    return np.asarray(
        [deg_mean, deg_var, clust, lam2, density, mpl],
        dtype=np.float32,
    )


def extract_features_batch(adjacencies: np.ndarray) -> np.ndarray:
    """Vectorised over the batch dim. Returns ``(B, 6) f32``."""
    return np.stack([extract_features(adjacencies[i]) for i in range(adjacencies.shape[0])])


# ---------------------------------------------------------------------------
# Classifier (pure JAX + optax)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassifierBundle:
    """Trained logistic regression + the feature column scaler.

    Persisted via pickle. The bundle is small (6 inputs × 6 classes ⇒
    42 weights + 6 biases; scaler holds 6 means + 6 stds): the
    committed file is well under 1 KB.
    """

    coef: np.ndarray  # (n_classes, n_features) f32
    intercept: np.ndarray  # (n_classes,) f32
    feature_mean: np.ndarray  # (n_features,) f32
    feature_std: np.ndarray  # (n_features,) f32
    family_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    cv_accuracy_mean: float
    cv_accuracy_std: float
    n_train_samples: int
    seed: int

    def save(self, path: Path | str) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: Path | str) -> ClassifierBundle:
        return pickle.loads(Path(path).read_bytes())

    def score(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(probs, labels)`` for a batch of feature vectors.

        Args:
            features: ``(B, 6) f32``.

        Returns:
            probs: ``(B, 6) f32`` softmax probabilities, in
                :data:`FAMILY_NAMES` order.
            labels: ``(B,) object`` predicted family name, with
                ``"unrecognised"`` substituted where
                ``max(probs) < UNRECOGNISED_THRESHOLD``.
        """
        x = (features - self.feature_mean) / self.feature_std
        logits = x @ self.coef.T + self.intercept
        m = logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits - m)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        argmax = probs.argmax(axis=-1)
        confident = probs.max(axis=-1) >= UNRECOGNISED_THRESHOLD
        labels = np.where(
            confident,
            np.asarray(self.family_names)[argmax],
            UNRECOGNISED_LABEL,
        )
        return probs.astype(np.float32), labels


def _fit_lr(
    x: np.ndarray, y: np.ndarray, *, seed: int, n_classes: int, num_steps: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a multinomial logistic regression by full-batch Adam.

    Args:
        x: ``(N, F) f32`` standardised features.
        y: ``(N,) int64`` class indices in ``[0, n_classes)``.
        seed: PRNG seed for parameter init.
        n_classes: Number of output classes.
        num_steps: Adam steps (default 2000; full-batch on 100K rows
            converges well before this).

    Returns:
        ``(coef, intercept)`` as numpy float32. Shapes
        ``(n_classes, F)`` and ``(n_classes,)``.
    """
    n, f = x.shape
    key = jax.random.key(seed)
    coef = jax.random.normal(key, (n_classes, f)) * 0.01
    intercept = jnp.zeros((n_classes,))

    x_j = jnp.asarray(x)
    y_j = jnp.asarray(y, dtype=jnp.int32)

    def loss_fn(params):
        c, b = params
        logits = x_j @ c.T + b  # (N, n_classes)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.mean(log_probs[jnp.arange(n), y_j])
        # L2 regularisation on coefficients (not intercept) — keeps the
        # solution well-defined when classes are perfectly separable.
        return nll + 1e-4 * jnp.sum(c * c)

    optimiser = optax.adam(learning_rate=0.1)
    opt_state = optimiser.init((coef, intercept))

    @jax.jit
    def step(params, opt_state):
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt = optimiser.update(grads, opt_state)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt, loss

    params = (coef, intercept)
    for _ in range(num_steps):
        params, opt_state, _ = step(params, opt_state)
    coef_final, intercept_final = params
    return np.asarray(coef_final, dtype=np.float32), np.asarray(intercept_final, dtype=np.float32)


def _stratified_kfold_indices(
    y: np.ndarray, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified k-fold split — keeps class proportions roughly balanced.

    Returns a list of ``(train_idx, test_idx)`` tuples, one per fold.
    """
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    classes = np.unique(y)
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        # Distribute indices of class c round-robin across folds.
        for k, sample_idx in enumerate(idx):
            folds[k % n_folds].append(int(sample_idx))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(y.shape[0])
    for k in range(n_folds):
        test_idx = np.asarray(folds[k], dtype=np.int64)
        train_mask = np.ones_like(all_idx, dtype=bool)
        train_mask[test_idx] = False
        splits.append((all_idx[train_mask], test_idx))
    return splits


def train_classifier(
    features: np.ndarray,
    labels: Iterable[str],
    *,
    n_folds: int = 10,
    seed: int = 0,
) -> ClassifierBundle:
    """Train multinomial logistic regression with k-fold cross-validation.

    Pure JAX + optax; no scikit-learn dependency.

    Args:
        features: ``(N, 6) f32`` extracted feature vectors.
        labels: Length-N iterable of family names; must use the names
            in :data:`FAMILY_NAMES`.
        n_folds: Cross-validation folds (default 10).
        seed: PRNG seed for the fold split + Adam init.

    Returns:
        :class:`ClassifierBundle` with the final-model weights (refit
        on the full data) and the cross-validation accuracy mean / std.

    Raises:
        ValueError: feature shape mismatch, unknown label.
    """
    labels_arr = np.asarray(list(labels))
    unknown = set(labels_arr) - set(FAMILY_NAMES)
    if unknown:
        raise ValueError(
            f"labels contain unknown families: {sorted(unknown)}; expected only {FAMILY_NAMES}"
        )
    if features.shape != (labels_arr.shape[0], N_FEATURES):
        raise ValueError(f"shape mismatch: features {features.shape}, labels {labels_arr.shape}")
    label_to_idx = {name: i for i, name in enumerate(FAMILY_NAMES)}
    y = np.asarray([label_to_idx[lab] for lab in labels_arr], dtype=np.int64)

    # Standardise.
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0, ddof=0)
    feature_std = np.where(feature_std > 0, feature_std, 1.0)
    x_std = (features - feature_mean) / feature_std

    # Cross-validation.
    accs: list[float] = []
    splits = _stratified_kfold_indices(y, n_folds, seed=seed)
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        coef, intercept = _fit_lr(
            x_std[tr_idx],
            y[tr_idx],
            seed=seed + fold_idx + 1,
            n_classes=N_FAMILIES,
        )
        logits_te = x_std[te_idx] @ coef.T + intercept
        pred = logits_te.argmax(axis=-1)
        accs.append(float((pred == y[te_idx]).mean()))
    cv_mean = float(np.mean(accs))
    cv_std = float(np.std(accs, ddof=0))

    # Final refit on the full data.
    coef, intercept = _fit_lr(x_std, y, seed=seed, n_classes=N_FAMILIES)

    return ClassifierBundle(
        coef=coef,
        intercept=intercept,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
        family_names=FAMILY_NAMES,
        feature_names=FEATURE_NAMES,
        cv_accuracy_mean=cv_mean,
        cv_accuracy_std=cv_std,
        n_train_samples=int(features.shape[0]),
        seed=int(seed),
    )


def family_distribution(labels: np.ndarray) -> dict[str, int]:
    """Tally per-family sample counts; includes ``"unrecognised"`` if present."""
    out: dict[str, int] = {name: 0 for name in FAMILY_NAMES}
    out[UNRECOGNISED_LABEL] = 0
    for lab in labels:
        out[str(lab)] = out.get(str(lab), 0) + 1
    return out


__all__: list[str] = [
    "FAMILY_NAMES",
    "FEATURE_NAMES",
    "N_FAMILIES",
    "N_FEATURES",
    "UNRECOGNISED_LABEL",
    "UNRECOGNISED_THRESHOLD",
    "ClassifierBundle",
    "extract_features",
    "extract_features_batch",
    "family_distribution",
    "train_classifier",
]
