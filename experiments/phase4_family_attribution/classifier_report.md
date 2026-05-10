# Family classifier — CV report (Phase 4 Experiment B)

- Corpus: `data/corpus_v1.arrow`
- Rows used: 100000
- Features: ('degree_mean', 'degree_var', 'clustering_coef', 'spectral_gap', 'density', 'mean_path_length')
- Classifier: multinomial logistic regression (pure JAX + optax)
- Folds: 10
- Seed: 0
- Feature extraction wall: 16.1s
- Training wall: 98.9s

## Cross-validation accuracy

**Mean: 0.8517 ± 0.0020**

## Per-family one-vs-rest accuracy (refit-on-full)

| family | accuracy |
|---|---:|
| er | 0.6707 |
| ba | 0.9858 |
| regular | 0.9999 |
| ws | 0.5414 |
| knn_sphere | 0.9366 |
| edge_swap | 0.9767 |

## Confusion matrix (rows = true, columns = predicted)

| true \\ pred | er | ba | regular | ws | knn_sphere | edge_swap |
|---|---:|---:|---:|---:|---:|---:|
| **er** | 11178 | 108 | 28 | 1597 | 2 | 3754 |
| **ba** | 68 | 16430 | 0 | 59 | 0 | 110 |
| **regular** | 0 | 0 | 16665 | 2 | 0 | 0 |
| **ws** | 1721 | 3 | 2701 | 9024 | 2153 | 1065 |
| **knn_sphere** | 0 | 0 | 1 | 1056 | 15609 | 0 |
| **edge_swap** | 14 | 53 | 0 | 322 | 0 | 16277 |

## Notes

The classifier is a deliberately *simple* baseline: 6 hand-
designed features + multinomial logistic regression. Phase 4 §6.2
of the technical note treats it as a sanity check on the Phase 3
mechanistic conjecture (high-λ₂ generation produces ER-like
graphs), not as a black-box benchmark.

If the CV accuracy were below 70 %, the right response would be
to (a) honestly report the limitation, (b) propose richer
features (spectral moments, motif counts), or (c) reframe the
technical-note section as a measurement of family separability.
