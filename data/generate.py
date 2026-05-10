"""Stratified corpus generator and CLI driver.

Usage:

.. code-block:: bash

    python -m data.generate --root-seed 0 --output data/corpus_v1.arrow --size 100000

The CLI is a thin wrapper around :func:`generate_corpus`, which is the
testable Python entry point. The driver:

1. Computes per-family quotas (~16,667 each at size=100,000), with one
   family short by the rounding remainder so totals sum exactly to
   ``size``.
2. Inside each family, sweeps the family's parameter list (defined in
   :data:`FAMILY_SWEEPS`) round-robin so within-family parameter
   distribution is itself uniform.
3. Spawns per-graph :class:`numpy.random.SeedSequence` from
   ``SeedSequence(root_seed).spawn(size)``, deterministic byte-for-
   byte across runs.
4. Generates each adjacency, validates it through
   :func:`graph_verifier.batch_analyze` in chunks of 50 000 (per
   `docs/DESIGN.md` §Verifier design throughput-peak finding), assigns ``lambda2_bucket`` =
   ``min(9, int(fiedler_value * 10 / n))``, builds the row dict.
5. Records every :class:`~data.generators.RetryExhausted` in a
   sidecar JSON next to the archive; substitutes the next parameter
   in the family's sweep on exhaustion (`docs/DESIGN.md` §Corpus design honesty
   forbids silent oversampling across families).
6. Writes the corpus atomically to disk via :func:`data.io.write_arrow`.

The driver is *self-contained*: it imports from :mod:`data.generators`,
:mod:`data.schema`, :mod:`data.io`, and :mod:`graph_verifier`. No
shared state.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from data.generators import (
    RetryExhausted,
    gen_ba,
    gen_edge_swap,
    gen_er,
    gen_knn_sphere,
    gen_regular,
    gen_ws,
)
from data.io import write_arrow

# ---------------------------------------------------------------------------
# Per-family parameter sweeps (`docs/DESIGN.md` §Corpus design parameter sweep design)
# ---------------------------------------------------------------------------

# Each tuple is the parameter dict the corresponding generator accepts
# (with `n` and `rng` injected by the driver). Quotas are split evenly
# across the sweep within a family.
FAMILY_SWEEPS: dict[str, tuple[dict[str, Any], ...]] = {
    # ER sweep extends to p=0.95 and p=0.99 so the high-λ₂ buckets
    # (8, 9) are populated. Empirical scan during the v1 corpus
    # generation found ER(p=0.9) maxes out at λ₂ ≈ 24.5 (bucket 7-8
    # boundary); p=0.95 and p=0.99 are needed for buckets 8 and 9
    # respectively. See `docs/DESIGN.md` §Corpus design honesty for the
    # rationale.
    "er": tuple({"p": p} for p in (0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 0.95, 0.99)),
    "ba": tuple({"m": m} for m in (1, 2, 3, 5, 8, 12)),
    "ws": tuple(
        {"k": k, "beta": beta} for k in (2, 4, 6, 8, 10) for beta in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0)
    ),
    # The configuration-model-with-rejection algorithm in
    # gen_regular has a feasibility floor: at n=30 the rejection
    # probability for k>=5 climbs steeply (empirical: k=5→3/20,
    # k>=6→0/20) because the chance of a *simple* pairing decays
    # super-exponentially with k for fixed n. Higher-k regular
    # coverage requires McKay-Wormald switching (out of scope; see
    # `docs/DESIGN.md` §Corpus design parameter sweep design). The high-degree
    # regime is supplied by ER(high p) and edge-swap from ER bases.
    "regular": tuple({"k": k} for k in (2, 3, 4)),
    "knn_sphere": tuple({"k": k} for k in (2, 3, 4, 5, 6, 8)),
    "edge_swap": tuple({"base_kind": "er", "n_swaps": s} for s in (10, 50, 200, 500, 1000)),
}

_GENERATOR_DISPATCH: dict[str, Callable[..., np.ndarray]] = {
    "er": gen_er,
    "ba": gen_ba,
    "ws": gen_ws,
    "regular": gen_regular,
    "knn_sphere": gen_knn_sphere,
    "edge_swap": gen_edge_swap,
}

# Validation chunk size: `docs/DESIGN.md` §Verifier design measured throughput peaking at
# k = 50 000 for batch_analyze on darwin/aarch64. Chunking smaller
# (e.g. 1 000) costs ~25 % per-task overhead.
_VALIDATION_CHUNK: int = 50_000


# ---------------------------------------------------------------------------
# Quota allocator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class FamilyQuota:
    """How many graphs a single family produces, broken down by sweep slot."""

    family: str
    per_sweep_slot: tuple[int, ...]

    @property
    def total(self) -> int:
        return sum(self.per_sweep_slot)


def _allocate_quotas(size: int) -> tuple[FamilyQuota, ...]:
    """Split ``size`` across families ~uniformly, then within-family.

    Strategy: ``size // 6`` to each family; the rounding remainder is
    given to the first family in iteration order. Inside each family,
    split the family's quota across its sweep slots, again giving the
    rounding remainder to slot 0.

    Total is exactly ``size`` (asserted at the bottom of this function).
    """
    families = list(FAMILY_SWEEPS.keys())
    base, rem = divmod(size, len(families))
    family_totals = [base + (1 if i < rem else 0) for i in range(len(families))]

    quotas: list[FamilyQuota] = []
    for family, total in zip(families, family_totals, strict=True):
        sweep = FAMILY_SWEEPS[family]
        slot_base, slot_rem = divmod(total, len(sweep))
        slots = tuple(slot_base + (1 if i < slot_rem else 0) for i in range(len(sweep)))
        quotas.append(FamilyQuota(family=family, per_sweep_slot=slots))

    grand_total = sum(q.total for q in quotas)
    assert grand_total == size, f"quota allocation off by {size - grand_total}; this is a bug"
    return tuple(quotas)


# ---------------------------------------------------------------------------
# Bucket assignment
# ---------------------------------------------------------------------------


def assign_bucket(fiedler_value: float, n: int) -> int:
    """Return the equal-width λ₂ bucket index in ``[0, 9]``.

    Buckets are equal-width over ``[0, n]`` with ten of width ``n / 10``;
    bucket 9 absorbs the right edge (so K_n with λ₂ = n lands in 9, not
    out of range).
    """
    bucket = int(fiedler_value * 10 / n)
    return min(9, max(0, bucket))


# ---------------------------------------------------------------------------
# Family-params helper
# ---------------------------------------------------------------------------


def _family_params_payload(family: str, params: dict[str, Any]) -> dict[str, Any]:
    """Project ``params`` onto the family_params struct's full key set.

    Every row carries the same set of keys (so the Arrow struct is
    well-typed); unused slots are ``None`` (translated to nulls by
    pyarrow).
    """
    return {
        "p": params.get("p"),
        "m": params.get("m"),
        "k": params.get("k"),
        "beta": params.get("beta"),
        "n_swaps": params.get("n_swaps"),
        "base_kind": params.get("base_kind"),
    }


# ---------------------------------------------------------------------------
# Validation pass
# ---------------------------------------------------------------------------


def _validate_in_chunks(
    adjacencies: list[np.ndarray],
    n: int,
    chunk: int = _VALIDATION_CHUNK,
) -> list[dict[str, Any]]:
    """Stack adjacencies into ``(chunk, n, n)`` batches and call the verifier.

    Returns a flat list of verifier-output dicts in the same order as
    the input. Imports ``graph_verifier`` lazily so unit tests that
    mock the generators can run on machines without the native
    extension built.
    """
    import graph_verifier as gv  # type: ignore[import-not-found]

    out: list[dict[str, Any]] = []
    for start in range(0, len(adjacencies), chunk):
        batch = np.stack(adjacencies[start : start + chunk])
        results = gv.batch_analyze(batch)
        out.extend(results)
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def generate_corpus(
    root_seed: int,
    output: Path | str,
    size: int = 100_000,
    n: int = 30,
    *,
    retries_sidecar: Path | str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate the stratified corpus and write the Arrow archive.

    Args:
        root_seed: Seed for the deterministic per-graph SeedSequence
            stream.
        output: Path to the Arrow archive. Parent must exist; the file
            is written atomically.
        size: Total number of graphs. Default 100_000 (`docs/DESIGN.md` §Corpus design).
        n: Vertex count per graph. Default 30.
        retries_sidecar: Path for the per-run JSON log of
            :class:`~data.generators.RetryExhausted` events. Defaults
            to ``output + ".retries.json"``. Pass ``""`` to skip.
        progress: Optional callable invoked with brief status strings
            for CLI feedback. Defaults to no-op.

    Returns:
        A summary dict with: ``size``, ``wall_clock_s``, ``archive_size_bytes``,
        ``family_counts``, ``bucket_counts`` (each a dict).

    Raises:
        RuntimeError: A row failed verifier validation (defense-in-depth;
            should be vacuous because each generator pre-validates).
    """
    output_path = Path(output)
    if retries_sidecar is None:
        sidecar_path: Path | None = output_path.with_suffix(output_path.suffix + ".retries.json")
    elif retries_sidecar == "":
        sidecar_path = None
    else:
        sidecar_path = Path(retries_sidecar)
    log = progress or (lambda _msg: None)

    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Quota allocation
    # ------------------------------------------------------------------
    quotas = _allocate_quotas(size)
    log(f"quotas: {[(q.family, q.total) for q in quotas]}")

    # ------------------------------------------------------------------
    # 2. Per-graph SeedSequence: index-keyed, not pre-spawned. Each
    #    cursor index produces a deterministic SeedSequence via
    #    spawn_key=(cursor,); this lets retry-exhausted slots advance
    #    the cursor without draining a fixed-size pool. Determinism is
    #    preserved: cursor=k always yields the same seed for a given
    #    root_seed regardless of total size or retry history.
    # ------------------------------------------------------------------

    def _seed_seq(cursor: int) -> np.random.SeedSequence:
        return np.random.SeedSequence(root_seed, spawn_key=(cursor,))

    # Hard cap on cursor advancement: prevents an infinite loop if every
    # slot is structurally infeasible. 100× the requested size is far
    # above the worst-case retry overhead we would tolerate.
    cursor_max = size * 100

    # ------------------------------------------------------------------
    # 3. Generate; record retry-exhaustion events; substitute next slot
    # ------------------------------------------------------------------
    adjacencies: list[np.ndarray] = []
    families_per_row: list[str] = []
    params_per_row: list[dict[str, Any]] = []
    seeds_per_row: list[int] = []
    retry_events: list[dict[str, Any]] = []

    cursor = 0
    for quota in quotas:
        sweep = FAMILY_SWEEPS[quota.family]
        for slot_idx, slot_count in enumerate(quota.per_sweep_slot):
            params = sweep[slot_idx]
            produced = 0
            slot_attempt = 0
            slot_giveup_after = max(slot_count * 5, 50)  # safety cap on a stuck slot
            while produced < slot_count and slot_attempt < slot_giveup_after:
                slot_attempt += 1
                if cursor >= cursor_max:
                    raise RuntimeError(
                        f"cursor exceeded {cursor_max} (size={size}); "
                        "indicates a structurally infeasible parameter sweep"
                    )
                seq = _seed_seq(cursor)
                rng = np.random.Generator(np.random.PCG64(seq))
                seed_low = int(seq.generate_state(1)[0]) & ((1 << 64) - 1)
                try:
                    adj = _GENERATOR_DISPATCH[quota.family](n=n, rng=rng, **params)
                except RetryExhausted as exc:
                    retry_events.append(
                        {
                            "family": exc.ctx.family,
                            "params": exc.ctx.params,
                            "seed_low64": exc.ctx.seed_low64,
                            "attempts": exc.attempts,
                            "cursor": cursor,
                        }
                    )
                    cursor += 1
                    # Don't increment `produced`; loop retries with the
                    # next cursor seed but the SAME slot params.
                    # If a slot is structurally infeasible the
                    # slot_giveup_after cap will eventually exit the
                    # while-loop, leaving the slot under-filled — the
                    # close-out reports it.
                    continue
                adjacencies.append(adj)
                families_per_row.append(quota.family)
                params_per_row.append(params)
                seeds_per_row.append(seed_low)
                produced += 1
                cursor += 1
            if produced < slot_count:
                log(
                    f"WARN: {quota.family}({params}) under-filled: "
                    f"{produced}/{slot_count} after {slot_attempt} attempts"
                )

    actual_size = len(adjacencies)
    log(f"generated {actual_size} graphs in {time.perf_counter() - t_start:.1f}s")

    # ------------------------------------------------------------------
    # 4. Validation pass via verifier (chunked)
    # ------------------------------------------------------------------
    t_val = time.perf_counter()
    verifier_results = _validate_in_chunks(adjacencies, n)
    log(f"verifier validation: {time.perf_counter() - t_val:.2f}s")

    # ------------------------------------------------------------------
    # 5. Build rows; defense-in-depth check on connectivity
    # ------------------------------------------------------------------
    rows: list[dict[str, Any]] = []
    for graph_id, (adj, family, params, seed, props) in enumerate(
        zip(
            adjacencies,
            families_per_row,
            params_per_row,
            seeds_per_row,
            verifier_results,
            strict=True,
        )
    ):
        if not props["is_connected"]:
            raise RuntimeError(
                f"row {graph_id} ({family}, {params}) reports is_connected=False "
                "after generator pre-validation; this is a bug in the generator"
            )
        rows.append(
            {
                "graph_id": graph_id,
                "family": family,
                "family_params": _family_params_payload(family, params),
                "seed": seed,
                "n": n,
                "adjacency": adj.tobytes(),
                "n_edges": int(props["n_edges"]),
                "is_connected": bool(props["is_connected"]),
                "fiedler_value": float(props["fiedler_value"]),
                "score_phi": float(props["score_phi"]),
                "min_degree": int(props["min_degree"]),
                "max_degree": int(props["max_degree"]),
                "mean_degree": float(props["mean_degree"]),
                "lambda2_bucket": assign_bucket(props["fiedler_value"], n),
            }
        )

    # ------------------------------------------------------------------
    # 6. Write archive atomically
    # ------------------------------------------------------------------
    write_arrow(
        rows,
        output_path,
        extra_metadata={
            "n": str(n),
            "root_seed": str(root_seed),
            "generator_set": "v1",
        },
        adjacency_size=n * n,
    )
    log(f"wrote {output_path}")

    # ------------------------------------------------------------------
    # 7. Sidecar
    # ------------------------------------------------------------------
    if sidecar_path is not None:
        sidecar_path.write_text(
            json.dumps(
                {
                    "root_seed": root_seed,
                    "size": actual_size,
                    "n": n,
                    "retry_events": retry_events,
                },
                indent=2,
                sort_keys=True,
            )
        )

    # ------------------------------------------------------------------
    # 8. Summary
    # ------------------------------------------------------------------
    family_counts: dict[str, int] = {}
    bucket_counts: dict[int, int] = {b: 0 for b in range(10)}
    for row in rows:
        family_counts[row["family"]] = family_counts.get(row["family"], 0) + 1
        bucket_counts[row["lambda2_bucket"]] += 1

    return {
        "size": actual_size,
        "wall_clock_s": time.perf_counter() - t_start,
        "archive_size_bytes": output_path.stat().st_size,
        "family_counts": family_counts,
        "bucket_counts": bucket_counts,
        "retry_events": len(retry_events),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_summary(summary: dict[str, Any]) -> str:
    fam_lines = "\n".join(
        f"    {fam:12s} {cnt:>7d}" for fam, cnt in sorted(summary["family_counts"].items())
    )
    buc_lines = "\n".join(
        f"    bucket {b}      {cnt:>7d}" for b, cnt in sorted(summary["bucket_counts"].items())
    )
    return (
        f"size: {summary['size']}\n"
        f"wall-clock: {summary['wall_clock_s']:.2f}s\n"
        f"archive size: {summary['archive_size_bytes'] / (1024 * 1024):.2f} MB\n"
        f"retry events: {summary['retry_events']}\n"
        f"family distribution:\n{fam_lines}\n"
        f"bucket distribution:\n{buc_lines}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data.generate",
        description="Generate the Stage 3 stratified graph corpus.",
    )
    parser.add_argument("--root-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--quiet", action="store_true", help="suppress per-step progress lines")
    args = parser.parse_args(argv)

    progress = (
        (lambda msg: None)
        if args.quiet
        else (lambda msg: print(f"[generate] {msg}", file=sys.stderr))
    )
    summary = generate_corpus(
        root_seed=args.root_seed,
        output=args.output,
        size=args.size,
        n=args.n,
        progress=progress,
    )
    print(_format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
