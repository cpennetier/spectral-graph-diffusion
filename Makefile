SHELL := /bin/bash

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

UV          ?= uv
CARGO       ?= cargo
COV_LINES   ?= 85
PY_COV      ?= 90

# ---------------------------------------------------------------------------
# Convenience targets
# ---------------------------------------------------------------------------

.PHONY: help
help:
	@echo "spectral-graph-diffusion — common commands"
	@echo ""
	@echo "  make sync             install Python deps via uv (creates .venv if absent)"
	@echo "  make build            build the Rust verifier as a Python extension (maturin)"
	@echo "  make test             run cargo test + pytest"
	@echo "  make test-rust        run only cargo test (release, --no-default-features)"
	@echo "  make test-py          run only pytest"
	@echo "  make lint             run cargo clippy + ruff"
	@echo "  make fmt              run cargo fmt + ruff format"
	@echo "  make fmt-check        check formatting without modifying"
	@echo "  make bench            run cargo bench (criterion; populated in Stage 2)"
	@echo "  make cov              run coverage gates (cargo llvm-cov + pytest --cov)"
	@echo "  make cov-rust         cargo llvm-cov (>= $(COV_LINES)% lines)"
	@echo "  make cov-py           pytest --cov (>= $(PY_COV)% lines)"
	@echo "  make verify           canonical green-or-red: sync + build + fmt-check + lint + data-smoke + test + cov"
	@echo "  make data             generate the full 100K corpus (~2 min; not in CI)"
	@echo "  make data-smoke       generate a 1K smoke corpus (CI-runnable; ~10s)"
	@echo "  make data-verify      sanity-check an existing archive at \$$ARCHIVE"
	@echo "  make data-determinism @slow byte-for-byte determinism test (excluded from verify)"
	@echo "  make test-slow        run all @slow-marked tests across the suite"
	@echo "  make clean            remove build artifacts"
	@echo ""
	@echo "  Phase 2 model targets:"
	@echo "  make model-test       model unit tests (CI-runnable)"
	@echo "  make model-smoke      Phase 2a smoke training (1K, ~5 min)"
	@echo "  make model-profile    Phase 2b profile sweep (writes profiling/2b/profile_report.md)"
	@echo "  make model-train-10k  Phase 2b 10K capstone (1-3 h on M2 Pro; preset=production)"
	@echo "  make tensorboard      open TensorBoard against the latest run/"
	@echo "  make train-resume     resume the latest training run from its latest checkpoint"
	@echo ""
	@echo "  Phase 2c GCP-side targets (run on the VM, see `docs/DESIGN.md` §Training protocol):"
	@echo "  make gpu-check        confirm JAX sees a GPU"
	@echo "  make sync-gpu         uv sync with --extra dev --extra model --extra gpu"
	@echo "  make build-gpu        sync-gpu + maturin build (use on the VM)"
	@echo "  make smoke-prod-gpu   10K production-config smoke (~30-60 min on T4)"
	@echo "  make train-prod-gpu   full 100K production training (~7-18 h on T4)"
	@echo "  make smoke-prod-cpu   smoke-prod equivalent for CPU dev hosts (--allow-cpu)"
	@echo "  make train-prod-cpu   train-prod equivalent for CPU dev hosts (--allow-cpu)"
	@echo "  make tensorboard-vm   start TensorBoard on the VM bound to all interfaces"
	@echo "  make logging-smoke    30-second laptop smoke for TrainingProgress + Heartbeat"
	@echo ""
	@echo "  Phase 3 sampling targets (laptop, CPU):"
	@echo "  make evaluate-first-look  CFG target-tracking on the trained checkpoint"
	@echo ""
	@echo "  Phase 4 experiment sweeps (laptop, CPU; ~8.7h unattended):"
	@echo "  make experiment-A     regime-flip sweep (~5.6h, 10x4x32 cells)"
	@echo "  make experiment-B     family attribution (~5min, after A)"
	@echo "  make experiment-C     Pareto frontier (~3h, 3x9x64 cells)"
	@echo "  make experiment-all   A then B then C, sequentially"
	@echo ""

# ---------------------------------------------------------------------------
# Python env
# ---------------------------------------------------------------------------

.PHONY: sync
sync:
	@echo "==> uv sync (with dev + model extras)"
	$(UV) sync --extra dev --extra model

# ---------------------------------------------------------------------------
# Rust build (Python extension)
# ---------------------------------------------------------------------------

.PHONY: build
build: sync
	@echo "==> maturin develop (release) for graph_verifier"
	$(UV) run maturin develop --manifest-path verifier/Cargo.toml --release

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

.PHONY: test-rust
test-rust:
	@echo "==> cargo test --release --no-default-features"
	cd verifier && $(CARGO) test --release --no-default-features

.PHONY: test-py
test-py: build
	@echo "==> pytest (-m 'not slow'; @slow runs via make data-determinism)"
	$(UV) run pytest -v -m "not slow"

.PHONY: test
test: test-rust test-py

# ---------------------------------------------------------------------------
# Lint / format
#
# Stage 2 reattaches the full clippy gate (Stage 1 had narrowed to
# `--lib -A dead_code` per the project's internal authoring rules; commits 7 + 8 + 12 of
# Stage 2 removed the underlying violations).
# ---------------------------------------------------------------------------

.PHONY: lint
lint:
	@echo "==> cargo clippy (--all-targets, -D warnings)"
	cd verifier && $(CARGO) clippy --all-targets --no-default-features -- -D warnings
	@echo "==> ruff check"
	$(UV) run ruff check .

.PHONY: fmt
fmt:
	@echo "==> cargo fmt"
	cd verifier && $(CARGO) fmt --all
	@echo "==> ruff format"
	$(UV) run ruff format .

# Stage 2 reattaches `cargo fmt --check` to the canonical gate (was
# deferred in Stage 1 because verifier/src/*.rs was not yet under
# rustfmt's defaults).

.PHONY: fmt-check
fmt-check: fmt-check-py fmt-check-rust

.PHONY: fmt-check-py
fmt-check-py:
	@echo "==> ruff format --check"
	$(UV) run ruff format --check .

.PHONY: fmt-check-rust
fmt-check-rust:
	@echo "==> cargo fmt --all --check"
	cd verifier && $(CARGO) fmt --all -- --check

# ---------------------------------------------------------------------------
# Benchmarks (criterion HTML reports land in verifier/target/criterion/)
# ---------------------------------------------------------------------------

.PHONY: bench
bench:
	@echo "==> cargo bench --no-default-features (criterion)"
	cd verifier && $(CARGO) bench --no-default-features
	@echo "==> HTML reports: verifier/target/criterion/report/index.html"

# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

.PHONY: cov
cov: cov-rust cov-py

# Stage 2 enforces the cargo coverage gate. The proptest harness in
# verifier/tests/proptest_fiedler.rs (commit 9) brings spectral.rs and
# graph.rs above the threshold via the rlib path; python.rs is
# excluded from the denominator because it is reachable only via PyO3
# (pytest exercises it; cargo cannot see that). See the project release notes
# Stage 2 close-out for the choice of --ignore-filename-regex.

.PHONY: cov-rust
cov-rust:
	@if ! $(CARGO) llvm-cov --version >/dev/null 2>&1; then \
		echo "==> cargo-llvm-cov not installed; install via 'cargo install cargo-llvm-cov'."; \
		echo "    Skipping locally; CI installs via taiki-e/install-action."; \
		exit 0; \
	fi
	@echo "==> cargo llvm-cov (--fail-under-lines $(COV_LINES), excluding python.rs)"
	cd verifier && $(CARGO) llvm-cov \
		--no-default-features \
		--ignore-filename-regex 'python\.rs$$' \
		--fail-under-lines $(COV_LINES)

.PHONY: cov-py
cov-py: build
	@echo "==> pytest --cov (fail under $(PY_COV)%; @slow deselected — see make data-determinism)"
	$(UV) run pytest -m "not slow" --cov=graph_verifier --cov=tests --cov-report=term-missing --cov-fail-under=$(PY_COV)

# test-py also deselects @slow so the canonical `make test` and
# `make verify` paths complete in <5s of pytest. Reproducibility audits
# explicitly invoke `make data-determinism`.

# ---------------------------------------------------------------------------
# Data layer (Stage 3)
# ---------------------------------------------------------------------------
#
# `data` generates the full 100K corpus on the developer host (~2 min);
# excluded from CI by design (large + slow). `data-smoke` is the
# CI-runnable proxy: 1K rows in ~10s, exercises every pipeline stage
# (driver, validation, schema, atomic write, mmap read).
#
# `data-determinism` runs the @slow test_data_idempotent.py pair
# (twice-with-same-seed → SHA-256-identical archives). Excluded from
# `make verify` because the runtime cost (~6s) is not justified for
# every CI run; reproducibility audits invoke it explicitly. The
# default pytest invocation deselects -m "slow" via the `@slow`
# pytest marker registered in pyproject.toml.

ROOT_SEED ?= 0
SIZE      ?= 100000
ARCHIVE   ?= data/corpus_v1.arrow

.PHONY: data
data: build
	@echo "==> generate corpus: root_seed=$(ROOT_SEED) size=$(SIZE) -> $(ARCHIVE)"
	$(UV) run python -m data.generate \
		--root-seed $(ROOT_SEED) \
		--output $(ARCHIVE) \
		--size $(SIZE)

.PHONY: data-smoke
data-smoke: build
	@echo "==> data smoke (1K ER graphs + round-trip + revalidation)"
	$(UV) run pytest tests/test_data_smoke.py -v --no-cov

.PHONY: data-verify
data-verify: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> data verify: open archive, count rows, sanity-check schema"
	$(UV) run python -c "from data.io import read_arrow; t = read_arrow('$(ARCHIVE)'); \
		print(f'rows={len(t)}'); \
		print(f'schema_version={t.schema.metadata[b\"schema_version\"].decode()}'); \
		print(f'columns={t.column_names}')"

.PHONY: data-determinism
data-determinism: build
	@echo "==> @slow byte-for-byte determinism (test_data_idempotent.py)"
	$(UV) run pytest tests/test_data_idempotent.py -v --no-cov -m slow

# `test-slow` runs *all* @slow tests across the suite. The default
# `make verify` path deselects them; this target re-includes them
# so the slow bucket isn't forgotten. Phase 4 added the experiment-
# driver tests under @slow (full T=500 sampling, ~25s/test on M2,
# ~3 min on Ubuntu CI); this target plus `data-determinism` together
# cover the slow bucket.

.PHONY: test-slow
test-slow: build
	@echo "==> pytest -m slow (all slow tests across the suite)"
	$(UV) run pytest -v --no-cov -m slow

# ---------------------------------------------------------------------------
# Phase 2a — denoiser tests + smoke training
# ---------------------------------------------------------------------------
#
# `model-test` runs the unit tests for `model/` (noise, GNN,
# diffusion, equivariance, smoke pytests). It is CI-runnable.
#
# `model-smoke` runs the full Phase 2a smoke training (1K graphs, 5
# epochs, batch 16) via the CLI in `python -m model.train`. It is
# ~5 minutes on M2 Pro and is NOT in CI (too slow); developers run
# it manually before opening a PR that touches `model/`.

.PHONY: model-test
model-test: build
	@echo "==> pytest model tests (-m 'not slow')"
	$(UV) run pytest tests/test_model_noise.py tests/test_model_gnn.py \
		tests/test_denoiser_equivariance.py tests/test_model_diffusion.py \
		tests/test_model_smoke.py tests/test_model_checkpoint.py \
		tests/test_model_logging.py tests/test_marginal_baseline.py \
		tests/test_model_sample.py tests/test_model_evaluate.py \
		tests/test_diversity.py tests/test_family_classifier.py \
		tests/test_experiments.py \
		-v --no-cov -m "not slow"

.PHONY: model-smoke
model-smoke: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> Phase 2a smoke training: 1K graphs, default config, ~5 min on M2 Pro"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 1000 \
		--epochs 5 \
		--batch-size 16 \
		--seed 0

# ---------------------------------------------------------------------------
# Phase 2b — profiling, 10K capstone, TensorBoard, resume helpers
# ---------------------------------------------------------------------------
#
# `model-profile` runs the §1.1 profile sweep (smoke, mid, production
# at multiple batch sizes) and writes the report to
# profiling/2b/profile_report.md. Profile artifacts are gitignored.
#
# `model-train-10k` runs the §1.5 capstone: 10K stratified subset,
# 20 epochs, batch 32, structured logs + Orbax checkpoints under
# runs/<id>/. Wall-clock 1-3 hours on M2 Pro depending on the
# config preset; defaults to production size.
#
# `tensorboard` opens the TB UI against the most recent run under
# runs/. Auto-detects the latest by mtime.
#
# `train-resume` resumes the most recent run from its latest
# checkpoint. Useful after a transient crash or interrupted run.

.PHONY: model-profile
model-profile: build
	@echo "==> Phase 2b profile sweep: smoke / mid / production"
	$(UV) run python -m model.profile \
		--configs smoke mid production \
		--warmup-steps 5 \
		--measure-steps 50 \
		--output profiling/2b/profile_report.md
	@echo "==> profiling/2b/profile_report.md"

CONFIG_PRESET ?= production
TRAIN_BATCH_SIZE ?= 32
TRAIN_EPOCHS ?= 20
RUN_ID ?= 2b_10k_$(shell date +%Y%m%d_%H%M%S)

.PHONY: model-train-10k
model-train-10k: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> Phase 2b 10K capstone training: preset=$(CONFIG_PRESET) batch=$(TRAIN_BATCH_SIZE) epochs=$(TRAIN_EPOCHS)"
	@echo "==> run id: $(RUN_ID)"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 10000 \
		--epochs $(TRAIN_EPOCHS) \
		--batch-size $(TRAIN_BATCH_SIZE) \
		--seed 0 \
		--config-preset $(CONFIG_PRESET) \
		--stratified \
		--output runs/$(RUN_ID) \
		--checkpoint-every 200 \
		--keep-last 3

.PHONY: tensorboard
tensorboard:
	@if [ ! -d runs ]; then \
		echo "==> no runs/ directory; run 'make model-train-10k' first."; \
		exit 1; \
	fi
	@LATEST=$$(ls -1dt runs/*/ 2>/dev/null | head -1); \
	if [ -z "$$LATEST" ]; then \
		echo "==> no run subdirectories under runs/."; \
		exit 1; \
	fi; \
	echo "==> tensorboard --logdir $$LATEST"; \
	$(UV) run tensorboard --logdir $$LATEST

.PHONY: train-resume
train-resume: build
	@if [ ! -d runs ]; then \
		echo "==> no runs/ directory; nothing to resume."; \
		exit 1; \
	fi
	@LATEST_RUN=$$(ls -1dt runs/*/ 2>/dev/null | head -1); \
	if [ -z "$$LATEST_RUN" ]; then \
		echo "==> no run subdirectories under runs/."; \
		exit 1; \
	fi; \
	LATEST_RUN=$${LATEST_RUN%/}; \
	LATEST_CKPT=$$(ls -1dt $$LATEST_RUN/checkpoints/[0-9]* 2>/dev/null | head -1); \
	if [ -z "$$LATEST_CKPT" ]; then \
		echo "==> no checkpoints under $$LATEST_RUN; nothing to resume."; \
		exit 1; \
	fi; \
	echo "==> resuming from $$LATEST_CKPT"; \
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 10000 \
		--output $$LATEST_RUN \
		--resume $$LATEST_CKPT \
		--config-preset $(CONFIG_PRESET) \
		--stratified \
		--epochs $(TRAIN_EPOCHS) \
		--batch-size $(TRAIN_BATCH_SIZE) \
		--seed 0 \
		--checkpoint-every 200 \
		--keep-last 3

# ---------------------------------------------------------------------------
# Phase 2c — GCP T4 production training (operator runbook in `docs/DESIGN.md` §Training protocol)
# ---------------------------------------------------------------------------
#
# These targets are designed to be invoked on the VM. The agent never
# touches the VM; the user follows `docs/DESIGN.md` §Training protocol runbook.
#
# `gpu-check`        - confirms JAX sees a GPU and a small matmul lands
#                      on it. The first thing the user runs after install.
# `sync-gpu`         - uv sync with --extra dev --extra model --extra gpu,
#                      i.e. install jax[cuda12] alongside the CPU model
#                      deps. Required on the VM before any train target.
# `build-gpu`        - sync-gpu + maturin build. Inherits the GPU sync.
# `smoke-prod-gpu`   - 10K-row, 5-epoch production-config run on a GPU
#                      host (~30-60 min, ~$0.30 on T4). Bug-hunt
#                      before the full run.
# `train-prod-gpu`   - 100K-row, 30-epoch production-config run on a
#                      GPU host (~7-18 h, ~$3-9 on T4). The capstone.
# `smoke-prod-cpu`   - same shape as smoke-prod-gpu but passes
#                      --allow-cpu so it works on a laptop CPU host.
#                      Useful for development/dry-run; not for
#                      production scale.
# `train-prod-cpu`   - long-form CPU equivalent. Not used in practice;
#                      kept for parity and CPU-host development.
# `tensorboard-vm`   - start TB on the VM bound to all interfaces; users
#                      wrap this in tmux via scripts/tensorboard_on_vm.sh.
# `logging-smoke`    - 30-second laptop-side smoke that exercises the
#                      TrainingProgress + Heartbeat path and verifies
#                      their artifacts; wired into `make verify`.
#
# Phase 2c follow-up §1.1: the original `smoke-prod` and `train-prod`
# targets implicitly inherited `--extra dev --extra model` from the
# `sync` rule, which on a GPU host UNINSTALLS the CUDA wheels and
# silently downgrades JAX to CPU. The split below makes the chosen
# extra explicit at the target name; a typo surfaces as "no such
# target" rather than a silent ~10x slowdown.

.PHONY: gpu-check
gpu-check:
	@echo "==> verifying JAX sees a GPU"
	$(UV) run python -c "import jax; ds = jax.devices(); print('Devices:', ds); \
		assert any('gpu' in str(d).lower() or 'cuda' in str(d).lower() for d in ds), \
			'Expected GPU device, got %s' % ds; \
		import jax.numpy as jnp; x = jax.device_put(jnp.ones((1024, 1024))); \
		y = (x @ x.T).block_until_ready(); \
		print('GPU matmul OK, shape=%s mean=%.4f' % (y.shape, float(y.mean())))"

.PHONY: sync-gpu
sync-gpu:
	@echo "==> uv sync (with dev + model + gpu extras)"
	$(UV) sync --extra dev --extra model --extra gpu

.PHONY: build-gpu
build-gpu: sync-gpu
	@echo "==> maturin develop (release) for graph_verifier (gpu env)"
	$(UV) run maturin develop --manifest-path verifier/Cargo.toml --release

.PHONY: smoke-prod-gpu
smoke-prod-gpu: build-gpu
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> production-config smoke (10K subset, 5 epochs, ~30-60 min on T4)"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 10000 \
		--epochs 5 \
		--config-preset production \
		--batch-size 32 \
		--stratified \
		--output runs/2c_smoke_$$(date -u +%Y%m%d_%H%M%S) \
		--seed 0 \
		--checkpoint-every 500 \
		--keep-last 3

.PHONY: train-prod-gpu
train-prod-gpu: build-gpu
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> full production training (100K, 30 epochs, ~7-18h, ~\$$3-9 on T4)"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 100000 \
		--epochs 30 \
		--config-preset production \
		--batch-size 32 \
		--stratified \
		--output runs/2c_prod_$$(date -u +%Y%m%d_%H%M%S) \
		--seed 0 \
		--checkpoint-every 1000 \
		--keep-last 3

.PHONY: smoke-prod-cpu
smoke-prod-cpu: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> production-config smoke on CPU (10K subset, 5 epochs; for development only)"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 10000 \
		--epochs 5 \
		--config-preset production \
		--batch-size 32 \
		--stratified \
		--output runs/2c_smoke_$$(date -u +%Y%m%d_%H%M%S) \
		--seed 0 \
		--checkpoint-every 500 \
		--keep-last 3 \
		--allow-cpu

.PHONY: train-prod-cpu
train-prod-cpu: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> full production training on CPU (100K, 30 epochs; impractically slow, dev only)"
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 100000 \
		--epochs 30 \
		--config-preset production \
		--batch-size 32 \
		--stratified \
		--output runs/2c_prod_$$(date -u +%Y%m%d_%H%M%S) \
		--seed 0 \
		--checkpoint-every 1000 \
		--keep-last 3 \
		--allow-cpu

# ---------------------------------------------------------------------------
# Phase 3 — CFG-guided sampling and target-tracking evaluation
# ---------------------------------------------------------------------------
#
# `evaluate-first-look` runs the Phase 3 first-look measurement against
# the production-trained checkpoint at step 52,000 (best checkpointed
# loss 0.3601 — the project release notes.
# 12 cells (3 targets × 4 weights) × 64 samples ⇒ ~minutes on M2 CPU.
# Output goes to a timestamped runs/ directory; the curated copy at
# experiments/phase3_first_look/results.json is updated by hand from the
# measurement run that the agent performs in the Phase 3 PR.

EVAL_CKPT ?= artifacts/release-v1-n30/checkpoints/52000

# ---------------------------------------------------------------------------
# Phase 4 — empirical sweeps (laptop CPU, sequential, ~8.7h unattended)
# ---------------------------------------------------------------------------
#
# `experiment-A`        Regime-flip sweep: 10 targets × 4 weights × 32
#                       samples; ~5.6h. Saves per-cell samples to
#                       experiments/phase4_regime_flip/samples/ (gitignored)
#                       so Experiment B can attribute them.
# `experiment-B`        Train the family classifier on the corpus +
#                       apply to A's saved samples. Writes
#                       classifier.pkl, classifier_report.md,
#                       family_distribution.json. ~5 min after A's
#                       samples are on disk.
# `experiment-C`        Pareto-frontier sweep at 3 anchor targets × 9 w
#                       × 64 samples per cell, with extra metrics
#                       (pairwise Hamming + feature covariance). The
#                       anchor targets are filled in from A's results;
#                       the default below is a safe placeholder if you
#                       run the targets explicitly.
# `experiment-all`      Run A, B, C in sequence (~8.7h).

.PHONY: experiment-A
experiment-A: build
	@if [ ! -d "$(EVAL_CKPT)" ]; then \
		echo "==> $(EVAL_CKPT) does not exist; download artifacts first."; \
		exit 1; \
	fi
	@echo "==> Phase 4 Experiment A — regime flip (10 × 4 × 32, ~5.6h)"
	$(UV) run python -m model.experiments sweep \
		--checkpoint $(EVAL_CKPT) \
		--targets 4,6,8,9,10,11,12,14,16,20 \
		--guidance-weights 0,1,2,4 \
		--num-samples 32 \
		--output experiments/phase4_regime_flip \
		--experiment-name phase4_regime_flip \
		--save-samples \
		--seed 0

.PHONY: experiment-B
experiment-B: build
	@echo "==> Phase 4 Experiment B — train classifier + attribute A's samples"
	@if [ ! -d "experiments/phase4_regime_flip/samples" ]; then \
		echo "==> Experiment A samples missing; run 'make experiment-A' first."; \
		exit 1; \
	fi
	$(UV) run python -m model.experiments family-attribution \
		--samples-dir experiments/phase4_regime_flip/samples \
		--classifier experiments/phase4_family_attribution/classifier.pkl \
		--output experiments/phase4_family_attribution

# Anchor targets for Experiment C. The headline run uses
# `EXP_C_TARGETS=8,12,16` which Experiment A informs (just-above-λ*_c,
# well-above, extrapolation). Override on the command line as needed.
EXP_C_TARGETS ?= 8,12,16

.PHONY: experiment-C
experiment-C: build
	@if [ ! -d "$(EVAL_CKPT)" ]; then \
		echo "==> $(EVAL_CKPT) does not exist."; \
		exit 1; \
	fi
	@echo "==> Phase 4 Experiment C — Pareto (3 × 9 × 64; targets=$(EXP_C_TARGETS), ~3h)"
	$(UV) run python -m model.experiments sweep \
		--checkpoint $(EVAL_CKPT) \
		--targets $(EXP_C_TARGETS) \
		--guidance-weights 0,0.5,1,1.5,2,3,4,6,8 \
		--num-samples 64 \
		--output experiments/phase4_pareto \
		--experiment-name phase4_pareto \
		--save-samples \
		--extra-metrics \
		--seed 0

.PHONY: experiment-all
experiment-all: experiment-A experiment-B experiment-C
	@echo "==> Phase 4 experiments A + B + C complete"

.PHONY: figures-phase4
figures-phase4:
	@echo "==> rendering Phase 4 figures (Typst-native, cetz/cetz-plot)"
	$(UV) run python -m model.figures all

.PHONY: evaluate-first-look
evaluate-first-look: build
	@if [ ! -d "$(EVAL_CKPT)" ]; then \
		echo "==> $(EVAL_CKPT) does not exist; download artifacts first."; \
		exit 1; \
	fi
	@echo "==> Phase 3 first-look: 3 targets × 4 weights × 64 samples"
	@RUN_DIR=runs/eval_first_look_$$(date -u +%Y%m%d_%H%M%S); \
	$(UV) run python -m model.evaluate \
		--checkpoint $(EVAL_CKPT) \
		--targets 2.0,6.0,12.0 \
		--guidance-weights 0.0,1.0,2.0,4.0 \
		--num-samples 64 \
		--output $$RUN_DIR \
		--seed 0 && \
	echo "==> wrote $$RUN_DIR/results.json"

.PHONY: tensorboard-vm
tensorboard-vm:
	@echo "==> launch TensorBoard on the VM (run inside a tmux session;"
	@echo "    see scripts/tensorboard_on_vm.sh for the wrapper)"
	$(UV) run tensorboard --logdir runs/ --bind_all --port 6006

.PHONY: logging-smoke
logging-smoke: build
	@if [ ! -f "$(ARCHIVE)" ]; then \
		echo "==> $(ARCHIVE) does not exist; run 'make data' first."; \
		exit 1; \
	fi
	@echo "==> 30-second logging UX smoke (TrainingProgress + Heartbeat)"
	@RUN_DIR=runs/logging_smoke_$$(date -u +%Y%m%d_%H%M%S); \
	$(UV) run python -m model.train \
		--corpus $(ARCHIVE) \
		--size 100 \
		--epochs 5 \
		--max-steps 50 \
		--config-preset smoke \
		--batch-size 8 \
		--num-diffusion-steps 50 \
		--print-every 5 \
		--output $$RUN_DIR \
		--seed 0 \
		--allow-cpu && \
	echo "==> verifying smoke artifacts in $$RUN_DIR" && \
	$(UV) run python -c "from pathlib import Path; import json; \
		run = Path('$$RUN_DIR'); \
		hb = json.loads((run / 'heartbeat.json').read_text()); \
		assert hb['status'] == 'completed', f'status={hb[\"status\"]}'; \
		assert hb['schema_version'] == '1.0', f'schema_version={hb[\"schema_version\"]}'; \
		jsonl = (run / 'log.jsonl').read_text().strip().splitlines(); \
		assert len(jsonl) >= 50, f'only {len(jsonl)} jsonl records'; \
		assert (run / 'tb').exists() and any((run / 'tb').iterdir()), 'tb dir empty'; \
		print('logging-smoke: PASS')"

# ---------------------------------------------------------------------------
# Verify — the single command
# ---------------------------------------------------------------------------

.PHONY: verify
verify: sync build fmt-check lint data-smoke test cov logging-smoke
	@echo ""
	@echo "==> make verify: GREEN."

# ---------------------------------------------------------------------------
# Phase 1 retrospective (Typst -> PDF) — private artifact
# ---------------------------------------------------------------------------
#
# The retrospective lives under the gitignored docs/private/ tree
# alongside the long-form learning doc. The conditional matches the
# paper-pdf target's handling of the private learning doc: a clean
# clone without the private file silently skips compilation rather
# than erroring.

.PHONY: retro-pdf
retro-pdf:
	@if ! command -v typst >/dev/null 2>&1; then \
		echo "==> typst is not installed."; \
		echo "    Install with: brew install typst (macOS) or"; \
		echo "    https://github.com/typst/typst/releases"; \
		exit 1; \
	fi
	@if [ -f docs/private/phase1-retrospective.typ ]; then \
		echo "==> compiling docs/private/phase1-retrospective.typ"; \
		typst compile --root . docs/private/phase1-retrospective.typ docs/private/phase1-retrospective.pdf; \
	else \
		echo "(skipping retrospective — file not present in this checkout)"; \
	fi

# ---------------------------------------------------------------------------
# Paper PDF (public arXiv-style note + private learning doc)
# ---------------------------------------------------------------------------
#
# Public paper `docs/paper.{typ,bib,pdf}` is committed to the repo;
# private learning doc `docs/private/phase1-learning.{typ,bib,pdf}` is
# gitignored (author's local artifact only). The conditional below makes
# this target safe on machines that do not have the gitignored private
# file (e.g., a CI runner cloning the public repo).

.PHONY: paper-pdf
paper-pdf:
	@if ! command -v typst >/dev/null 2>&1; then \
		echo "==> typst is not installed."; \
		echo "    Install with: brew install typst (macOS) or"; \
		echo "    https://github.com/typst/typst/releases"; \
		exit 1; \
	fi
	@echo "==> compiling docs/paper.typ"
	typst compile --root . docs/paper.typ docs/paper.pdf
	@if [ -f docs/private/phase1-learning.typ ]; then \
		echo "==> compiling docs/private/phase1-learning.typ"; \
		typst compile --root . docs/private/phase1-learning.typ docs/private/phase1-learning.pdf; \
	else \
		echo "(skipping private learning doc — file not present in this checkout)"; \
	fi

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

.PHONY: clean
clean:
	@echo "==> rm artifacts"
	cd verifier && $(CARGO) clean
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage *.profraw verifier/target
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
