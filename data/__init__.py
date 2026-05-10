"""Data layer for spectral-graph-diffusion (Stage 3).

Public API (split across three modules to keep boundaries clean):

* ``data.generators`` — six graph generator families (ER, BA, WS,
  k-regular, KNN-on-sphere, edge-swap) producing ``np.uint8 (n, n)``
  symmetric, zero-diagonal, *connected* adjacency matrices. Each
  generator pre-validates its output and accepts an explicit
  ``numpy.random.Generator`` for byte-for-byte determinism.
* ``data.schema`` — single source of truth for ``SCHEMA_VERSION`` and
  ``build_arrow_schema``. See `docs/DESIGN.md` §Corpus design for the versioning policy.
* ``data.io`` — atomic write / mmap read / stratified sampling over
  Arrow IPC archives. See `docs/DESIGN.md` §Corpus design for the budget rationale.
* ``data.generate`` — CLI driver. ``python -m data.generate
  --root-seed 0 --output data/corpus_v1.arrow --size 100000``.

Architectural references:

* `docs/DESIGN.md` §Corpus design — data budget, six families,
  Arrow IPC schema versioning policy, distributional contract.

Top-level imports are intentionally absent: each consumer imports
``data.generators``, ``data.schema``, ``data.io``, or ``data.generate``
directly. This keeps the package import-time cheap (numpy + pyarrow
only land when actually needed) and avoids cycles between submodules.
"""
