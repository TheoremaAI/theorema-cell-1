# Reproducibility, Bundle Layout & Verification Guide

All source code, split manifests, benchmark downloaders, evaluation scripts, SHA-256 verification receipts, and pre-fitted `safetensors` checkpoints for **Theorema-Cell-1** are distributed together in our gated Hugging Face repository:

- **Code & Weights Bundle (`gated: auto`, instant approval):** [`https://huggingface.co/TheoremaAI/theorema-cell-1`](https://huggingface.co/TheoremaAI/theorema-cell-1)
- **Preprint (PDF):** [`assets/theorema-cell-1-preprint.pdf`](assets/theorema-cell-1-preprint.pdf)

---

## 1. Complete Bundle Layout (on Hugging Face)

Cloning `https://huggingface.co/TheoremaAI/theorema-cell-1` provides the exact directory layout referenced throughout the paper:

```text
theorema-cell-1/
├── LICENSE                        # CC BY-NC-SA 4.0 (non-commercial research)
├── NOTICE                         # Attribution for pinned CC-BY-4.0 / CC0 upstream priors & screens + GEARS MIT
├── CITATION.cff                   # Citation metadata
├── README.md                      # Model Card & benchmark replication tables
├── pyproject.toml                 # Minimal dependencies + optional [hub] & [eval] extras
├── uv.lock                        # Locked dependency graph
├── train.py                       # CLI training entry point (--privatize supported on transport & unseen_perturbation)
├── infer.py                       # CLI inference & gene-aligned single-cell decoding entry point
├── scripts/
│   ├── build_priors.py            # SHA-256-pinned builder (STRING v12 + RWR, EBI GOA v249 BP/CC/MF, Reactome v98)
│   └── download_benchmark_data.py # Cold-start downloader (Replogle, Systema, Figshare, zero-shot CSVs)
├── src/theorema_cell/
│   ├── operator.py                # Cross-context, unseen, combinatorial & zero-shot context predictor
│   ├── priors.py                  # Permissive CC-BY biological pathway & interaction priors
│   ├── decoder.py                 # Iterative Poisson-inspired mean-matching single-cell decoder
│   └── reliability.py             # Strictly nested 5-fold isotonic confidence & abstention head
├── splits/
│   ├── B3_2000_genes.json         # Exact 2,000-gene coordinate index for Replogle-Nadig B3
│   └── B3_{hepg2,k562,rpe1,jurkat}.json
├── weights/                       # 365.4 MiB total pure float32/int32 safetensors + JSON (0 pickle files)
│   ├── priors/{priors.safetensors,priors_meta.json}
│   ├── replogle_nadig/{hepg2,k562,rpe1,jurkat}/{config.json,operator.safetensors}
│   └── systema/{adamson,norman,rpe1,k562}/{config.json,operator.safetensors}
├── benchmarks/
│   ├── B3_CONTEXTS.json           # Canonical fitted context order for Replogle-Nadig B3
│   ├── run_b3.py                  # Official cell-eval 0.8.2 + matched pseudobulk replication
│   ├── run_decoder_ablation.py    # 4-arm B3 single-cell decoder ablation (paper Table 5)
│   ├── run_systema.py             # Systema, pre-2019 GO, Norman combo, 4-line unseen & LODO zero-shot suite
│   ├── audit_receipt.py           # Cryptographic SHA-256 receipt generator & verifier
│   ├── b3_results.json            # Full 23-metric + paired bootstrap + calibration results
│   ├── decoder_ablation_results.json
│   ├── b3_per_query.csv           # Per-perturbation scores across all 1,657 B3 queries
│   ├── systema_results.json       # Full Systema, pre-2019 audit, Norman combo, pure unseen & zero-shot results
│   └── AUDIT_RECEIPT.json         # SHA-256 manifest of all 27 weights, splits, and benchmark outputs
└── tests/
    ├── test_theorema_cell.py      # Hermetic unit, anti-leakage, privatize, combo, zero-shot & sync tests
    └── test_transport_cli.py      # Donor-slot ordering, partial-donor coverage & CLI round-trip tests
```

---

## 2. Step-by-Step Verification & Benchmark Replication

After submitting the instant-access form on Hugging Face and authenticating via `hf auth login`:

```bash
git clone https://huggingface.co/TheoremaAI/theorema-cell-1
cd theorema-cell-1
uv sync --extra eval --extra hub
uv pip install -e . --no-deps

# 1. Run all 28 hermetic unit, anti-leakage, nested-fold isolation, privatize, and CLI tests
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 uv run --extra eval pytest -v

# 2. Verify cryptographic SHA-256 digests of all 27 shipped weights, splits, and result files
uv run python benchmarks/audit_receipt.py --verify --require-weights

# 3. Cold-start rebuild of SHA-256-pinned priors & public benchmark datasets (~30 GB download)
uv run python scripts/build_priors.py --out-dir outputs/rebuilt_priors
uv run python scripts/download_benchmark_data.py --include-eval-baselines

# 4. Fit a new checkpoint on any Perturb-seq .h5ad screen (pass --privatize for rank-reduced primal export)
uv run python train.py --task unseen_perturbation \
    --h5ad data/systema/adamson/perturb_processed.h5ad \
    --pert-col condition --control-label ctrl --modality crispri \
    --priors-dir outputs/rebuilt_priors --out-dir outputs/adamson_ckpt

# 5. Run CLI inference directly
uv run --extra hub python infer.py \
    --checkpoint TheoremaAI/theorema-cell-1 \
    --subfolder weights/systema/adamson \
    --priors-dir TheoremaAI/theorema-cell-1 \
    --priors-subfolder weights/priors \
    --queries DDRGK1,SEC61A1,PREB \
    --out-npz outputs/adamson_preds.npz

# 6. Replicate full B3 (cell-eval 0.8.2), decoder ablation, and Systema/Norman/Zero-Shot suites
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 uv run --extra eval python benchmarks/run_b3.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 uv run --extra eval python benchmarks/run_decoder_ablation.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 uv run --extra eval python benchmarks/run_systema.py
```

---

## 3. Pinned Upstream Archives (SHA-256)

`scripts/build_priors.py` and `scripts/download_benchmark_data.py` verify exact digests prior to execution:

- **STRING v12.0 protein info** (`9606.protein.info.v12.0.txt.gz`):
  `144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c`
- **STRING v12.0 detailed links** (`9606.protein.links.detailed.v12.0.txt.gz`):
  `28a2ea3b22c964e691c0f2f934c5e3e397a4b0a12c833d8787fa02b7847b91b6`
- **EBI GOA Release 249** (`goa_human.gaf.249.gz`):
  `10e4bbd1655098e01f471359fb10c1b82c9a66cf6afe3011e04d2373e72256cc`
- **Reactome Release 98** (`UniProt2Reactome.txt`):
  `e16cf600292fc592957daf696ab5ffd9373ed6b49582def5988ec5bedfcc48cf`
- **Replogle–Nadig Preprint** (`arcinstitute/Replogle-Nadig-Preprint`, rev `833d2be9f604dd656ebaddf875d9ad3fbf5dda0d`, `replogle.h5ad`):
  `2c53aadd1bbbaee7604b579b2592034a0b9d9bfa9eecfc6cdc622a9d2e205c77`

---

## 4. Cross-Platform Determinism & Runtime Notes

- `AUDIT_RECEIPT.json` (`audit_receipt.py --verify --require-weights`) checks exact SHA-256 integrity of the distributed `weights/`, `splits/`, and deterministic `priors.safetensors`.
- Refitting checkpoints from scratch across different OS/BLAS backends (e.g., macOS `Accelerate` vs. Linux `OpenBLAS`) produces byte-identical `config.json` manifests while IEEE-754 floating-point summation order (`~1e-14` to `1e-6`) produces distinct `.safetensors` digests; benchmark metrics reproduce within `< 1e-8` on `Systema` and `±0.001` on B3 4-line means.
- At `OMP_NUM_THREADS=2` (~6 GB peak RAM on Apple M4 Pro), all four cross-context B3 checkpoints fit in `162.6 s` total including strictly nested 5-fold `ReliabilityHead` calibration (`38.0–43.1 s` per line); full cold-start evaluation takes ~18–22 min for `run_b3.py` on its first run (computing real and `State` Wilcoxon DE tables; ~9 min once cached) and ~8–16 min for `run_systema.py` across all 8 suites.
