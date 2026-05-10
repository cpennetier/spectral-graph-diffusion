"""Generate Typst-native (cetz / cetz-plot) figures from Phase 4 JSONs.

The contract from §2 of the Phase 4 prompt: vector PDFs, Typst-only,
no matplotlib. The four Phase 4 figures are produced here:

* :func:`emit_figure_1_target_tracking` — heatmap of mean target gap
  per ``(target, w)`` cell from Experiment A.
* :func:`emit_figure_2_family_distribution` — stacked bar from
  Experiment B's family-distribution JSON.
* :func:`emit_figure_3_pareto` — three-panel Pareto frontier from
  Experiment C (gap × pairwise-Hamming, one panel per anchor target).
* :func:`emit_figure_4_duality` — pure-conceptual schematic of search
  vs generation as duals; no measurement data.

Each ``emit_*`` function writes a ``.typ`` file under
``docs/figures/`` and runs ``typst compile`` to produce the
corresponding PDF under ``figures/``.

The Typst sources are intentionally explicit — values inlined as
arrays — so a future reviewer can read the figure source and verify
the data match the JSON without re-running the experiments.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_FIGURES = REPO_ROOT / "docs" / "figures"
PDFS_DIR = REPO_ROOT / "figures"


def _typst_compile(typ_path: Path, pdf_path: Path) -> None:
    """Compile a ``.typ`` file to PDF via the system ``typst`` binary."""
    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIGURES.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["typst", "compile", str(typ_path), str(pdf_path)],
        check=True,
        cwd=REPO_ROOT,
    )


def _pivot_results(
    results: list[dict[str, Any]],
) -> tuple[list[float], list[float], list[list[float]]]:
    """Pivot a flat list of cells to ``(targets, weights, gap[t][w])``."""
    targets = sorted({c["target_lambda2"] for c in results})
    weights = sorted({c["guidance_weight"] for c in results})
    gap = [
        [
            next(c for c in results if c["target_lambda2"] == t and c["guidance_weight"] == w)[
                "target_gap_l1_mean"
            ]
            for w in weights
        ]
        for t in targets
    ]
    return targets, weights, gap


# ---------------------------------------------------------------------------
# Figure 1 — target tracking heatmap (from Experiment A)
# ---------------------------------------------------------------------------


def emit_figure_1_target_tracking(
    results_json: Path | str,
    out_typ: Path | str | None = None,
    out_pdf: Path | str | None = None,
) -> Path:
    """Render the regime-flip heatmap from Experiment A's results.json.

    Cells are coloured by mean target-gap (clipped to [0, 5] for visual
    contrast). Annotations show achieved λ₂ ± std.
    """
    out_typ = Path(out_typ or DOCS_FIGURES / "phase4_target_tracking.typ")
    out_pdf = Path(out_pdf or PDFS_DIR / "phase4_target_tracking.pdf")
    payload = json.loads(Path(results_json).read_text())
    results = payload["results"]
    targets, weights, gap = _pivot_results(results)
    achieved = {
        (c["target_lambda2"], c["guidance_weight"]): (
            c["achieved_lambda2_mean"],
            c["achieved_lambda2_std"],
        )
        for c in results
    }

    # Build Typst source. cetz draw + manual rect grid (cetz-plot does
    # not have a first-class heatmap; the rect+content idiom is small
    # enough to author by hand).
    cell_w = 1.6
    cell_h = 0.55
    n_cols = len(weights)
    n_rows = len(targets)
    src_lines: list[str] = []
    src_lines.append('#import "@preview/cetz:0.4.2"')
    src_lines.append("")
    src_lines.append("#set page(width: auto, height: auto, margin: 0.5cm)")
    src_lines.append('#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)')
    src_lines.append("")
    src_lines.append("#cetz.canvas({")
    src_lines.append("  import cetz.draw: *")

    # Color helper: gap in [0, 5], 0 = green, 5 = red, > 5 = dark red.
    def gap_color(g: float) -> str:
        g_clip = min(max(g, 0.0), 5.0)
        # Smooth HSV-ish from green (gap=0) through yellow to red (gap=5).
        if g_clip <= 2.5:
            t = g_clip / 2.5
            r = int(40 + (235 - 40) * t)
            gg = int(180 + (220 - 180) * t)
            b = int(60 - 60 * t)
        else:
            t = (g_clip - 2.5) / 2.5
            r = 235
            gg = int(220 - (220 - 30) * t)
            b = 60
        return f"rgb({r}, {gg}, {b})"

    # Cells.
    for i, t_val in enumerate(targets):
        for j, w_val in enumerate(weights):
            g = gap[i][j]
            col = gap_color(g)
            x = j * cell_w
            y = (n_rows - 1 - i) * cell_h  # row 0 at top
            ach_mean, ach_std = achieved[(t_val, w_val)]
            label = f"{ach_mean:.2f}±{ach_std:.2f}"
            src_lines.append(
                f"  rect(({x}, {y}), ({x + cell_w}, {y + cell_h}), "
                f"fill: {col}, stroke: rgb(60, 60, 60) + 0.3pt)"
            )
            src_lines.append(
                f"  content(({x + cell_w / 2}, {y + cell_h / 2}), text(size: 7pt)[{label}])"
            )
    # Y-axis labels (targets).
    for i, t_val in enumerate(targets):
        y = (n_rows - 1 - i) * cell_h + cell_h / 2
        src_lines.append(f"  content(({-0.6}, {y}), text(size: 8pt)[$lambda^* = {t_val:g}$])")
    # X-axis labels (weights).
    for j, w_val in enumerate(weights):
        x = j * cell_w + cell_w / 2
        src_lines.append(f"  content(({x}, {-0.4}), text(size: 8pt)[$w = {w_val:g}$])")
    # Axis titles.
    src_lines.append(
        f"  content(({n_cols * cell_w / 2}, {n_rows * cell_h + 0.3}), "
        f'text(size: 9pt, weight: "bold")[Target tracking heatmap '
        f"(mean achieved $lambda_2 plus.minus $std per cell; cell colour = mean L1 gap)])"
    )
    src_lines.append("})")
    out_typ.write_text("\n".join(src_lines) + "\n")
    _typst_compile(out_typ, out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 2 — family distribution stacked bar (from Experiment B)
# ---------------------------------------------------------------------------


def emit_figure_2_family_distribution(
    family_json: Path | str,
    out_typ: Path | str | None = None,
    out_pdf: Path | str | None = None,
    fixed_w: float = 0.0,
) -> Path:
    """Stacked bar of family-distribution-by-target at a fixed ``w``.

    Default ``fixed_w=0.0`` shows the unconditional sample distribution
    across targets — the headline plot. (Other ``w`` values are
    available; they are visually similar at high λ* due to the 32/32-ER
    saturation.)
    """
    out_typ = Path(out_typ or DOCS_FIGURES / "phase4_family_distribution.typ")
    out_pdf = Path(out_pdf or PDFS_DIR / "phase4_family_distribution.pdf")
    payload = json.loads(Path(family_json).read_text())
    cells_at_w = [c for c in payload["per_cell"] if abs(c["guidance_weight"] - fixed_w) < 1e-6]
    cells_at_w.sort(key=lambda c: c["target_lambda2"])

    # Family color order (rainbow-ish, colorblind-tolerant).
    families = ["er", "ba", "regular", "ws", "knn_sphere", "edge_swap", "unrecognised"]
    family_colors = {
        "er": "rgb(31, 119, 180)",
        "ba": "rgb(255, 127, 14)",
        "regular": "rgb(44, 160, 44)",
        "ws": "rgb(214, 39, 40)",
        "knn_sphere": "rgb(148, 103, 189)",
        "edge_swap": "rgb(140, 86, 75)",
        "unrecognised": "rgb(127, 127, 127)",
    }

    bar_w = 0.7
    bar_gap = 0.5
    full_h = 5.0  # vertical units; each bar runs 0..full_h

    src_lines: list[str] = []
    src_lines.append('#import "@preview/cetz:0.4.2"')
    src_lines.append("")
    src_lines.append("#set page(width: auto, height: auto, margin: 0.5cm)")
    src_lines.append('#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)')
    src_lines.append("")
    src_lines.append("#cetz.canvas({")
    src_lines.append("  import cetz.draw: *")

    for i, cell in enumerate(cells_at_w):
        x = i * (bar_w + bar_gap)
        n = cell["n_samples"]
        y_cum = 0.0
        for fam in families:
            count = cell["distribution"].get(fam, 0)
            if count == 0:
                continue
            h = full_h * count / n
            col = family_colors[fam]
            src_lines.append(
                f"  rect(({x}, {y_cum}), ({x + bar_w}, {y_cum + h}), "
                f"fill: {col}, stroke: rgb(255, 255, 255) + 0.5pt)"
            )
            y_cum += h
        # Target label below the bar.
        src_lines.append(
            f"  content(({x + bar_w / 2}, {-0.3}), "
            f"text(size: 7pt)[$lambda^* = {cell['target_lambda2']:g}$])"
        )

    # Legend.
    legend_x = len(cells_at_w) * (bar_w + bar_gap) + 0.5
    for k, fam in enumerate(families):
        ly = full_h - 0.4 - k * 0.5
        col = family_colors[fam]
        src_lines.append(f"  rect(({legend_x}, {ly}), ({legend_x + 0.3}, {ly + 0.3}), fill: {col})")
        src_lines.append(
            f'  content(({legend_x + 0.45}, {ly + 0.15}), text(size: 7pt)[{fam}], anchor: "west")'
        )

    title_y = full_h + 0.5
    src_lines.append(
        f"  content(({len(cells_at_w) * (bar_w + bar_gap) / 2}, {title_y}), "
        f'text(size: 9pt, weight: "bold")[Family attribution by $lambda^*$ at $w = {fixed_w:g}$])'
    )
    src_lines.append(
        f"  content(({-0.4}, {full_h / 2}), text(size: 8pt)[fraction of samples], angle: 90deg)"
    )
    src_lines.append("})")
    out_typ.write_text("\n".join(src_lines) + "\n")
    _typst_compile(out_typ, out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 3 — diversity-fidelity Pareto frontier (from Experiment C)
# ---------------------------------------------------------------------------


def emit_figure_3_pareto(
    pareto_json: Path | str,
    out_typ: Path | str | None = None,
    out_pdf: Path | str | None = None,
) -> Path:
    """Three-panel Pareto: x = mean target gap, y = pairwise Hamming.

    One panel per anchor target. Each ``w`` is a labelled point.
    """
    out_typ = Path(out_typ or DOCS_FIGURES / "phase4_pareto.typ")
    out_pdf = Path(out_pdf or PDFS_DIR / "phase4_pareto.pdf")
    payload = json.loads(Path(pareto_json).read_text())
    results = payload["results"]
    targets = sorted({c["target_lambda2"] for c in results})

    # Panel layout: 3 panels in a row, each ~5cm wide.
    panel_w = 5.0
    panel_h = 5.0
    panel_gap = 1.0

    # Find the global gap and Hamming ranges across all panels for axis
    # consistency; viewers compare panel-to-panel.
    all_gap = [c["target_gap_l1_mean"] for c in results]
    all_h = [c["pairwise_hamming_mean"] for c in results if c["pairwise_hamming_mean"] is not None]
    gap_max = max(max(all_gap, default=1.0), 0.5)
    h_min = min(all_h, default=0.0)
    h_max = max(all_h, default=1.0)
    h_min = max(0.0, h_min - 0.02)
    h_max = min(1.0, h_max + 0.02)

    src_lines: list[str] = []
    src_lines.append('#import "@preview/cetz:0.4.2"')
    src_lines.append('#import "@preview/cetz-plot:0.1.3"')
    src_lines.append("")
    src_lines.append("#set page(width: auto, height: auto, margin: 0.5cm)")
    src_lines.append('#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)')
    src_lines.append("")
    src_lines.append("#cetz.canvas({")
    src_lines.append("  import cetz.draw: *")
    src_lines.append("  import cetz-plot.plot")

    for k, t_val in enumerate(targets):
        cells = sorted(
            (c for c in results if c["target_lambda2"] == t_val),
            key=lambda c: c["guidance_weight"],
        )
        x_origin = k * (panel_w + panel_gap)
        # Build the (x=gap, y=hamming) point list.
        pts = [(c["target_gap_l1_mean"], c["pairwise_hamming_mean"]) for c in cells]
        src_lines.append(f'  group(name: "p{k}", {{')
        src_lines.append(f"    set-origin(({x_origin}, 0))")
        src_lines.append(
            f"    plot.plot(size: ({panel_w}, {panel_h}),"
            f" x-label: [target gap (L1)], y-label: [pairwise Hamming],"
            f" x-min: 0, x-max: {gap_max + 0.5:.3f},"
            f" y-min: {h_min:.3f}, y-max: {h_max:.3f}, {{"
        )
        # Curve (sorted by w).
        pt_str = ", ".join(f"({x:.4f}, {y:.4f})" for x, y in pts)
        src_lines.append(f'      plot.add(({pt_str}), mark: "o", style: (stroke: blue + 1pt))')
        src_lines.append("    })")
        # Add w-labels next to each point.
        for c, (gx, gy) in zip(cells, pts, strict=True):
            # Convert plot coords to canvas coords. Approximate: not
            # ideal but readable. We position labels relative to the
            # plot bounding box (panel origin at (0, 0), panel size
            # (panel_w, panel_h), x range [0, gap_max+0.5], y range
            # [h_min, h_max]).
            cx = panel_w * gx / (gap_max + 0.5)
            cy = panel_h * (gy - h_min) / (h_max - h_min)
            src_lines.append(
                f"    content(({cx + 0.15}, {cy + 0.15}), "
                f'text(size: 7pt)[$w={c["guidance_weight"]:g}$], anchor: "west")'
            )
        # Panel title.
        src_lines.append(
            f"    content(({panel_w / 2}, {panel_h + 0.6}), "
            f'text(size: 9pt, weight: "bold")[$lambda^* = {t_val:g}$])'
        )
        src_lines.append("  })")

    src_lines.append(
        f"  content(({(len(targets) * (panel_w + panel_gap) - panel_gap) / 2}, "
        f"{panel_h + 1.4}), "
        f'text(size: 10pt, weight: "bold")'
        f"[Diversity-fidelity Pareto frontier (one panel per anchor target)])"
    )
    src_lines.append("})")
    out_typ.write_text("\n".join(src_lines) + "\n")
    _typst_compile(out_typ, out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# Figure 4 — search vs generation duality (no data)
# ---------------------------------------------------------------------------


def emit_figure_4_duality(
    out_typ: Path | str | None = None,
    out_pdf: Path | str | None = None,
) -> Path:
    """Conceptual schematic: search trajectory vs parallel sampling arrows."""
    out_typ = Path(out_typ or DOCS_FIGURES / "phase4_duality.typ")
    out_pdf = Path(out_pdf or PDFS_DIR / "phase4_duality.pdf")
    src = """#import "@preview/cetz:0.4.2"

#set page(width: auto, height: auto, margin: 0.5cm)
#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)

#cetz.canvas({
  import cetz.draw: *

  // Two stacked panels: left = PatternBoost (search), right = diffusion (generation).
  let pw = 5.5
  let ph = 4.5
  let gap = 1.5

  // --- LEFT PANEL: PatternBoost search trajectory ----------------------------
  group(name: "search", {
    rect((0, 0), (pw, ph), stroke: rgb(80, 80, 80) + 0.5pt, fill: rgb(245, 245, 250))
    content((pw / 2, ph + 0.4), text(weight: "bold")[Search-side: PatternBoost])
    // Random init at lower-left.
    circle((0.6, 0.7), radius: 0.18, fill: rgb(180, 180, 180), stroke: none)
    content((0.6, 0.4), text(size: 7pt)[random init], anchor: "north")
    // Curve through intermediate points.
    let traj = ((0.6, 0.7), (1.4, 1.5), (2.0, 2.7), (3.0, 3.0), (3.6, 3.7))
    line(..traj, stroke: rgb(31, 119, 180) + 1pt, mark: (end: "stealth"))
    // Target region (upper right) — a satisfying-graph "well".
    rect((4.0, 3.0), (5.0, 4.0), fill: rgb(50, 180, 80, 30%), stroke: rgb(50, 180, 80) + 0.6pt)
    content((4.5, 3.5), text(size: 7pt)[satisfying region])
    content((pw / 2, -0.3), text(size: 7pt, fill: rgb(80, 80, 80))[graph space (schematic)])
  })

  // --- RIGHT PANEL: diffusion-CFG parallel arrows ----------------------------
  group(name: "diffusion", {
    set-origin((pw + gap, 0))
    rect((0, 0), (pw, ph), stroke: rgb(80, 80, 80) + 0.5pt, fill: rgb(250, 245, 245))
    content((pw / 2, ph + 0.4), text(weight: "bold")[Generation-side: diffusion + CFG])
    // Noise blob at upper-left.
    let noise = (0.7, 3.7)
    circle(noise, radius: 0.35, fill: rgb(160, 160, 160, 60%), stroke: none)
    content((noise.at(0), noise.at(1) - 0.6), text(size: 7pt)[Bernoulli noise], anchor: "north")
    // Three target wells: low-λ*, mid-λ*, high-λ*.
    rect((4.0, 0.2), (4.9, 1.0), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 0.6), text(size: 7pt)[low $lambda^*$])
    rect((4.0, 1.8), (4.9, 2.6), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 2.2), text(size: 7pt)[mid $lambda^*$])
    rect((4.0, 3.3), (4.9, 4.1), fill: rgb(214, 39, 40, 25%), stroke: rgb(214, 39, 40) + 0.5pt)
    content((4.45, 3.7), text(size: 7pt)[high $lambda^*$])
    // Three arrows from noise to the three wells.
    line(noise, (4.0, 0.6), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    line(noise, (4.0, 2.2), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    line(noise, (4.0, 3.7), stroke: rgb(214, 39, 40) + 0.8pt, mark: (end: "stealth"))
    content((pw / 2, -0.3), text(size: 7pt, fill: rgb(80, 80, 80))[graph space (schematic)])
  })

  content((pw + gap / 2, ph + 1.1),
    text(size: 10pt, weight: "bold")[Search vs. generation as duals])
})
"""
    out_typ.write_text(src)
    _typst_compile(out_typ, out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Figure 5 — logit-diff diagnostic (paper §6.2 mechanism)
# ---------------------------------------------------------------------------


def _downsample_indices(num_steps: int, stride: int) -> list[int]:
    """Indices used to subsample a length-T per-step series to ~T/stride
    evenly spaced points (forward time; index 0 ↔ step T).
    """
    if num_steps == 0:
        return []
    idxs = list(range(0, num_steps, stride))
    if idxs[-1] != num_steps - 1:
        idxs.append(num_steps - 1)
    return idxs


def _band_lines(
    idxs: list[int],
    mean_per_t: list[float],
    std_per_t: list[float],
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Build the (upper, lower) lines of a ±1 std band as two
    plottable point sequences. The figure draws them as thin strokes
    rather than a filled polygon — cetz-plot 0.1.2's ``plot.add``
    surface does not accept polygon-fill kwargs, and at our
    numerical scale the per-graph std is ~1e-8 so the band has
    essentially zero visible width regardless.
    """
    upper = [(i, mean_per_t[i] + std_per_t[i]) for i in idxs]
    lower = [(i, mean_per_t[i] - std_per_t[i]) for i in idxs]
    return upper, lower


def emit_figure_5_logit_diff(
    results_json: Path | str,
    out_typ: Path | str | None = None,
    out_pdf: Path | str | None = None,
    *,
    max_per_graph_lines: int = 32,
) -> Path:
    """Render the §6.2 mechanism diagnostic from per-graph results.json.

    Three panels, one per anchor target. Each panel plots:

    - Up to ``max_per_graph_lines`` thin faint grey per-graph traces of
      Δlog p along the conditional trajectory.
    - The conditional-trajectory mean as a bold solid line.
    - A ±1 standard-deviation shaded band around the mean.
    - A horizontal reference line at Δlog p = 0.

    The unconditional trajectory is intentionally omitted from the figure;
    the cond/uncond batch-mean equivalence is captured in the caption
    rather than as a redundant second line per panel.
    """
    out_typ = Path(out_typ or DOCS_FIGURES / "phase4_logit_diff.typ")
    out_pdf = Path(out_pdf or PDFS_DIR / "phase4_logit_diff.pdf")
    payload = json.loads(Path(results_json).read_text())
    cells = payload["cells"]
    targets = payload["targets"]
    num_steps = int(payload["config"]["num_diffusion_steps"])

    # Subsample density — keep the figure light. ~80 points per curve.
    stride = max(1, num_steps // 80)
    idxs = _downsample_indices(num_steps, stride)

    # Group cells by (target, mode).
    by_target_mode: dict[tuple[float, str], dict] = {}
    for cell in cells:
        by_target_mode[(float(cell["target_lambda2"]), cell["trajectory_mode"])] = cell

    # Per-panel pre-computation of per-graph delta arrays + per-step
    # mean and std (across the graph axis). We use the conditional
    # trajectory's per-graph traces.
    panel_data: list[dict] = []
    all_vals: list[float] = []
    for t_val in targets:
        cell = by_target_mode[(float(t_val), "conditional")]
        per_graph_cond = cell["log_p_cond_per_graph_per_t"]
        per_graph_uncond = cell["log_p_uncond_per_graph_per_t"]
        n_graphs = len(per_graph_cond)
        per_graph_delta = [
            [c - u for c, u in zip(g_cond, g_uncond, strict=True)]
            for g_cond, g_uncond in zip(per_graph_cond, per_graph_uncond, strict=True)
        ]
        mean_per_t = [sum(g[i] for g in per_graph_delta) / n_graphs for i in range(num_steps)]
        var_per_t = [
            sum((g[i] - mean_per_t[i]) ** 2 for g in per_graph_delta) / n_graphs
            for i in range(num_steps)
        ]
        std_per_t = [v**0.5 for v in var_per_t]
        for g in per_graph_delta:
            all_vals.extend(g)
        for m, s in zip(mean_per_t, std_per_t, strict=True):
            all_vals.extend((m - s, m + s))
        panel_data.append(
            {
                "t_val": float(t_val),
                "per_graph_delta": per_graph_delta,
                "mean_per_t": mean_per_t,
                "std_per_t": std_per_t,
            }
        )

    y_min = min(all_vals)
    y_max = max(all_vals)
    pad = 0.10 * max(abs(y_min), abs(y_max), 1e-6)
    y_min_p = y_min - pad
    y_max_p = y_max + pad

    panel_w = 5.5
    panel_h = 4.0
    panel_gap = 0.8
    src_lines: list[str] = [
        '#import "@preview/cetz:0.4.2"',
        '#import "@preview/cetz-plot:0.1.2"',
        "",
        "#set page(width: auto, height: auto, margin: 0.5cm)",
        '#set text(font: ("New Computer Modern", "Times New Roman"), size: 9pt)',
        "",
        "#cetz.canvas({",
        "  import cetz.draw: *",
    ]

    for panel_idx, panel in enumerate(panel_data):
        t_val = panel["t_val"]
        per_graph_delta = panel["per_graph_delta"]
        mean_per_t = panel["mean_per_t"]
        std_per_t = panel["std_per_t"]

        x_offset = panel_idx * (panel_w + panel_gap)
        src_lines.append(f'  group(name: "panel{panel_idx}", {{')
        src_lines.append(f"    set-origin(({x_offset}, 0))")
        src_lines.append("    cetz-plot.plot.plot(")
        src_lines.append(f"      size: ({panel_w}, {panel_h}),")
        src_lines.append(f"      x-tick-step: {num_steps // 4},")
        src_lines.append("      x-label: text(size: 8pt)[diffusion step $t$ (T → 1)],")
        if panel_idx == 0:
            src_lines.append(
                '      y-label: text(size: 8pt)[$Delta log p$ (edge $= 1$) $= log p_("cond") - log p_("uncond")$],'
            )
        else:
            src_lines.append("      y-label: none,")
        src_lines.append(f"      x-min: 0, x-max: {num_steps},")
        src_lines.append(f"      y-min: {y_min_p:.4f}, y-max: {y_max_p:.4f},")
        src_lines.append("      legend: none,")
        src_lines.append("      {")

        # ±1 std band — drawn as two thin grey-blue stroked lines
        # rather than a filled polygon (cetz-plot 0.1.2's add() does
        # not accept polygon-fill kwargs). At our numerical scale the
        # per-graph std is ~1e-8 (float32 noise floor), so this draws
        # essentially on top of the mean line — see the figure caption.
        upper_pts, lower_pts = _band_lines(idxs, mean_per_t, std_per_t)
        upper_str = ", ".join(f"({i}, {v:.5f})" for i, v in upper_pts)
        lower_str = ", ".join(f"({i}, {v:.5f})" for i, v in lower_pts)
        src_lines.append(
            "        cetz-plot.plot.add(style: (stroke: "
            "(paint: rgb(31, 119, 180, 60), thickness: 0.4pt)), "
            f"({upper_str}))"
        )
        src_lines.append(
            "        cetz-plot.plot.add(style: (stroke: "
            "(paint: rgb(31, 119, 180, 60), thickness: 0.4pt)), "
            f"({lower_str}))"
        )

        # Per-graph thin faint traces.
        n_lines = min(len(per_graph_delta), max_per_graph_lines)
        for g_idx in range(n_lines):
            g = per_graph_delta[g_idx]
            pts_str = ", ".join(f"({i}, {g[i]:.5f})" for i in idxs)
            src_lines.append(
                "        cetz-plot.plot.add(style: (stroke: "
                "(paint: rgb(120, 120, 120, 70), thickness: 0.4pt)), "
                f"({pts_str}))"
            )

        # Bold conditional-trajectory mean line.
        mean_pts_str = ", ".join(f"({i}, {mean_per_t[i]:.5f})" for i in idxs)
        src_lines.append(
            '        cetz-plot.plot.add(label: "cond. trajectory mean", '
            "style: (stroke: (paint: rgb(31, 119, 180), thickness: 1.6pt)), "
            f"({mean_pts_str}))"
        )

        # Zero reference line.
        src_lines.append(
            "        cetz-plot.plot.add(style: (stroke: (paint: rgb(120, 120, 120), "
            "thickness: 0.5pt)), "
            f"((0, 0), ({num_steps}, 0)))"
        )
        src_lines.append("      }")
        src_lines.append("    )")
        src_lines.append(
            f"    content(({panel_w / 2}, {panel_h + 0.6}), "
            f'text(size: 10pt, weight: "bold")[$lambda^* = {t_val:g}$])'
        )
        src_lines.append("  })")

    title_x = (len(targets) * (panel_w + panel_gap) - panel_gap) / 2
    src_lines.append(
        f"  content(({title_x}, {panel_h + 1.4}), "
        f'text(size: 10pt, weight: "bold")[Per-step CFG amplification direction '
        f"$Delta log p$ (edge $= 1$)])"
    )
    # Shared legend below the panels.
    legend_y = -0.9
    legend_x = title_x - 4.0
    src_lines.append(
        f"  line(({legend_x}, {legend_y}), ({legend_x + 0.6}, {legend_y}), "
        f"stroke: (paint: rgb(31, 119, 180), thickness: 1.6pt))"
    )
    src_lines.append(
        f'  content(({legend_x + 0.7}, {legend_y}), anchor: "west", '
        f"text(size: 8pt)[mean (cond. trajectory)])"
    )
    legend_x2 = legend_x + 3.0
    src_lines.append(
        f"  line(({legend_x2}, {legend_y}), ({legend_x2 + 0.6}, {legend_y}), "
        f"stroke: (paint: rgb(31, 119, 180, 60), thickness: 0.4pt))"
    )
    src_lines.append(
        f'  content(({legend_x2 + 0.7}, {legend_y}), anchor: "west", '
        f"text(size: 8pt)[$plus.minus 1$ std])"
    )
    legend_x3 = legend_x2 + 1.8
    src_lines.append(
        f"  line(({legend_x3}, {legend_y}), ({legend_x3 + 0.6}, {legend_y}), "
        f"stroke: (paint: rgb(120, 120, 120, 70), thickness: 0.4pt))"
    )
    src_lines.append(
        f'  content(({legend_x3 + 0.7}, {legend_y}), anchor: "west", '
        f"text(size: 8pt)[per-graph traces])"
    )
    src_lines.append("})")

    out_typ.write_text("\n".join(src_lines) + "\n")
    _typst_compile(out_typ, out_pdf)
    return out_pdf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="model.figures")
    parser.add_argument(
        "figure",
        choices=["1", "2", "3", "4", "5", "all"],
        help="Which figure to render.",
    )
    parser.add_argument(
        "--phase4-regime-flip",
        type=Path,
        default=REPO_ROOT / "experiments" / "phase4_regime_flip" / "results.json",
    )
    parser.add_argument(
        "--phase4-family",
        type=Path,
        default=REPO_ROOT
        / "experiments"
        / "phase4_family_attribution"
        / "family_distribution.json",
    )
    parser.add_argument(
        "--phase4-pareto",
        type=Path,
        default=REPO_ROOT / "experiments" / "phase4_pareto" / "results.json",
    )
    parser.add_argument(
        "--phase4-logit-diff",
        type=Path,
        default=REPO_ROOT / "experiments" / "phase4_logit_diagnostic" / "results.json",
    )
    args = parser.parse_args(argv)

    rendered: list[Path] = []
    if args.figure in ("1", "all"):
        rendered.append(emit_figure_1_target_tracking(args.phase4_regime_flip))
    if args.figure in ("2", "all"):
        rendered.append(emit_figure_2_family_distribution(args.phase4_family))
    if args.figure in ("3", "all"):
        rendered.append(emit_figure_3_pareto(args.phase4_pareto))
    if args.figure in ("4", "all"):
        rendered.append(emit_figure_4_duality())
    if args.figure in ("5", "all"):
        rendered.append(emit_figure_5_logit_diff(args.phase4_logit_diff))
    for p in rendered:
        print(f"  -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
