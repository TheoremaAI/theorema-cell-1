# Theorema-Cell-1

**[Paper (PDF)](docs/assets/theorema-cell-1-preprint.pdf)** · **[Code & Weights (Hugging Face)](https://huggingface.co/TheoremaAI/theorema-cell-1)** · **[Reproducibility Docs](docs/REPRODUCIBILITY.md)** · **[Theorema AI](https://www.theorema.ai)** · **License: CC BY-NC-SA 4.0 (Non-Commercial)**

> **Code & Pre-Fitted Weights Access:** Complete Python source code (`src/`, `train.py`, `infer.py`), benchmark replication scripts (`benchmarks/`), split manifests (`splits/`), cryptographic SHA-256 receipts (`benchmarks/AUDIT_RECEIPT.json`), and all eight pre-fitted `safetensors` checkpoints + 7-channel biological prior pack (`weights/`, `365.4 MiB`, `0` pickle files) are hosted together with instant automatic access (`gated: auto`) on Hugging Face: **[`huggingface.co/TheoremaAI/theorema-cell-1`](https://huggingface.co/TheoremaAI/theorema-cell-1)**.

**Theorema-Cell-1** is a compact, standalone perturbation-response framework released under **`CC BY-NC-SA 4.0`** for non-commercial research across **four genetic perturbation regimes**:
1. **Cross-context genetic transport** (predicting a knockdown's response in a partially screened target cell line from measured responses in donor contexts + target unperturbed controls).
2. **Unseen single-gene perturbations** (predicting CRISPRi / CRISPRa responses for genes never perturbed in any context, from 100% `CC BY 4.0` / `CC0` SHA-256-pinned biological priors).
3. **Combinatorial perturbations** (predicting double-gene `A + B` perturbations across Both-Seen, One-Seen, and Neither-Seen splits).
4. **Zero-shot cellular contexts** (predicting responses in an entirely unscreened cell line from its unperturbed control profile alone — outperforming `State SE-600M` across all 4/4 Replogle lines without any pretraining corpus).

All model weights are serialized in **pure `float32`/`int32` `safetensors` + JSON** (`0` pickle artifacts), require **zero observational pretraining corpus**, fit on CPU, and use **100% commercially permissive, SHA-256-pinned priors** (`STRING v12.0` `experimental + database` channels only plus Personalized PageRank / RWR, `EBI GOA Release 249` `GO_BP + GO_CC + GO_MF`, and `Reactome Release 98`).

![Theorema-Cell-1 Architecture](docs/assets/fig0_architecture.png)

---

## Biological Capabilities

Recent benchmark audits ([Ahlmann-Eltze et al., 2025](https://doi.org/10.1038/s41592-025-02772-6); [Viñas Torné et al., 2025 / Systema](https://doi.org/10.1038/s41587-025-02777-8); [Brilli & Georgila, 2026 / Zo-1](https://arxiv.org/abs/2612.04139)) show that large-scale single-cell pretraining (`25.6M–564M+` cells, `55M–8B` parameters) buys representation smoothness rather than causal intervention accuracy. **Theorema-Cell-1** organizes single-cell genetic perturbation prediction around five biological functions on CPU with zero observational pretraining:

1. **Permissive Biological Pathway & Interaction Grounding (`src/theorema_cell/priors.py`)**
   - Uses four SHA-256-pinned, commercially permissive archives (`20,065` human HGNC genes): `STRING v12.0` (`experimental + database >= 0.70` only; `textmining` and `coexpression` excluded), all three Gene Ontology aspects (`GO_BP`, `GO_CC`, `GO_MF`) from `EBI GOA v249` (auditable under `--max-gaf-date 20181231`), `Reactome v98`, and high-confidence protein-complex neighborhoods (`>= 0.80`).
2. **Cross-Context Genetic Transport (`fit_transport` / `predict_transport`)**
   - Transfers measured perturbation responses from unpooled donor cell lines into a target cellular context while respecting the target's unperturbed baseline state (`90 / 0 / 2` raw, `88 / 0 / 4` Holm-92 head-to-head vs. `State` across `1,657` held-out perturbations; all four B3 checkpoints fit in `162.6 s` total on two CPU threads, `38.0–43.1 s` per line including strictly nested 5-fold reliability calibration).
   - Supports `--privatize` target-anonymous checkpoint export (zero training rows, zero `fit_targets`, `-0.0019` pseudobulk gap vs. full checkpoint).
3. **Unseen Single-Gene & Combinatorial Prediction (`fit_unseen`, `fit_combinatorial`)**
   - **Unseen single-gene**: Predicts transcriptional responses for genes never perturbed in any cellular context using multi-hop network diffusion and *cis*-censored *trans* fitting, reducing spurious self-knockdown effects in co-complex predictions (`--privatize` supported).
   - **Combinatorial (`A + B`)**: Models deviations from additive single-gene responses across both-seen, one-seen, and neither-seen gene-pair splits.
4. **Zero-Shot Cellular Context Transfer (`fit_predict_zeroshot_lodo`)**
   - Predicts perturbation outcomes in a completely unscreened cell line using only its unperturbed baseline control profile (`0.395` 4-line mean under strictly nested `2 -> 1` LOLO-CV, outperforming `State SE-600M` across all four Replogle lines with zero target-line perturbation data touched).
5. **Single-Cell Population Realization & Confidence Calibration (`src/theorema_cell/decoder.py`, `reliability.py`)**
   - Iterative Poisson-inspired mean-matching decoder converts predicted condition means into physically bounded (`[0, ln(10,000)]`) single-cell profiles that restore cell-to-cell variation and conserve condition means to `< 10^{-5}` in `float32`.
   - Strictly nested 5-fold out-of-fold calibrated `ReliabilityHead` estimates expected Pearson correlation before seeing ground truth (`5-bin ECE = 0.021` in-line OOF / `0.039` strict out-of-line vs. `Zo-1` published `0.051`), reducing failure rate (`< 0.2`) from `17.1%` overall to `2.4%` in the top 50% and `0.0%` in the top 25%.

---

## Benchmark Summary

Complete benchmark scripts (`benchmarks/run_b3.py`, `benchmarks/run_decoder_ablation.py`, `benchmarks/run_systema.py`), split manifests (`splits/`), machine-readable JSON outputs, and SHA-256 verification (`benchmarks/AUDIT_RECEIPT.json`) are included in the [Hugging Face repository](https://huggingface.co/TheoremaAI/theorema-cell-1) (full walkthrough in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)).

### 1. Cross-Context Genetic Transport — Replogle–Nadig B3 (`cell-eval == 0.8.2`)

Each of the four Replogle–Nadig CRISPRi cell lines is held out in turn (`1,657` total test perturbations across `2,000` HVGs). Both **Theorema-Cell-1** and **State** (`arcinstitute/Replogle-Nadig-Models`, `X_hvg` arm) are rescored through the identical `cell-eval == 0.8.2` pipeline against shared real Wilcoxon DE tables. **Zo-1** values are quoted from [Brilli & Georgila (2026), Table 2](https://arxiv.org/abs/2612.04139).

| Held-out line ($n$) | Model | W/L/I vs State | Pearson $\Delta \uparrow$ | DE Spearman $\uparrow$ | Direction $\uparrow$ | Overlap@N $\uparrow$ | DE Recall $\uparrow$ | MSE $\Delta \downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HepG2** ($380$) | **Theorema-Cell-1** | **23 / 0 / 0** (`22/0/1` Holm) | **0.546** | **0.751** | **0.942** | **0.248** | **0.362** | **0.0052** |
| | Zo-1 *(published)* | 23 / 0 / 0 | 0.502 | 0.710 | 0.916 | **0.248** | 0.361 | 0.0056 |
| | State (`X_hvg`, rescored) | — | 0.371 | 0.504 | 0.774 | 0.147 | 0.213 | 0.0073 |
| **K562** ($407$) | **Theorema-Cell-1** | **23 / 0 / 0** (`23/0/0` Holm) | **0.497** | **0.753** | **0.915** | **0.243** | 0.334 | **0.0029** |
| | Zo-1 *(published)* | 23 / 0 / 0 | 0.445 | 0.715 | 0.897 | **0.243** | **0.348** | 0.0031 |
| | State (`X_hvg`, rescored) | — | 0.320 | 0.490 | 0.748 | 0.106 | 0.159 | 0.0039 |
| **RPE1** ($421$) | **Theorema-Cell-1** | **21 / 0 / 2** (`20/0/3` Holm) | **0.645** | **0.760** | **0.897** | **0.324** | **0.398** | **0.0065** |
| | Zo-1 *(published)* | 17 / 2 / 4 | 0.615 | 0.722 | 0.879 | 0.286 | 0.383 | 0.0073 |
| | State (`X_hvg`, rescored) | — | 0.482 | 0.536 | 0.770 | 0.255 | 0.371 | 0.0106 |
| **Jurkat** ($449$) | **Theorema-Cell-1** | **23 / 0 / 0** (`23/0/0` Holm) | **0.496** | **0.634** | **0.907** | 0.225 | 0.287 | **0.0048** |
| | Zo-1 *(published)* | 23 / 0 / 0 | 0.451 | 0.600 | 0.888 | **0.239** | **0.324** | 0.0051 |
| | State (`X_hvg`, rescored) | — | 0.334 | 0.371 | 0.736 | 0.118 | 0.159 | 0.0066 |
| **4-Line Mean** ($1{,}657$) | **Theorema-Cell-1** | **90 / 0 / 2** (`88/0/4` Holm) | **0.546** | **0.724** | **0.915** | **0.260** | 0.345 | **0.0049** |
| | Zo-1 *(published)* | 86 / 2 / 4 (`83/1/8` Holm) | 0.503 | 0.687 | 0.895 | 0.254 | **0.354** | 0.0053 |
| | State (`X_hvg`, rescored) | — | 0.377 | 0.475 | 0.757 | 0.156 | 0.225 | 0.0071 |

- **Matched preprint `X_hvg` 2,000-gene panel pseudobulks & `--privatize`**: On identical `train`-only 2,000-HVG `X_hvg` pseudobulks, `Theorema-Cell-1` averages **`0.541`** (`0.543 / 0.493 / 0.631 / 0.498`; `0.544` on `train+val`) vs. matched local `Zo-1` closed-form ridge (`0.519`) and published **Xaira X-Cell 55M** (`0.514` on HepG2 vs. our `0.543`). Target-anonymous `--privatize` primal export reaches **`0.539`** (`-0.0019` vs. full dual).

---

### 2. Selective Prediction & Calibration (`1,657` B3 Queries)

| Model / Ordering | Spearman $\rho \uparrow$ | AUROC ($\Delta < 0.2$) $\uparrow$ | 5-Bin ECE (OOF / Out-of-Line) $\downarrow$ | All (100%) | Top 75% | Top 50% | Top 25% | Failed ($<0.2$) All $\rightarrow$ Top 50% $\rightarrow$ Top 25% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Theorema-Cell-1 (`ReliabilityHead`)** | 0.848 | 0.877 | **0.021 / 0.039** | **0.546** | **0.654** | 0.753 | **0.858** | **17.1% $\rightarrow$ 2.4% $\rightarrow$ 0.0%** |
| **Theorema-Cell-1 ($\|\hat{\delta}\|_2$ norm)** | 0.835 | 0.860 | — | **0.546** | 0.650 | **0.754** | 0.857 | **17.1% $\rightarrow$ 2.4% $\rightarrow$ 0.0%** |
| Zo-1 (`ReliabilityHead`, published) | **0.867** | **0.899** | — / 0.051 | 0.503 | 0.618 | 0.732 | 0.845 | 22.3% $\rightarrow$ 2.3% $\rightarrow$ 0.2% |

---

### 3. Unseen Single-Gene Perturbations — Systema Benchmark (`GEARS simulation`, Seeds 1–3)

| Dataset (Modality, Pairs) | Model | Pearson $\Delta \uparrow$ | $\Delta_{20} \uparrow$ | **Pearson $\Delta_{\text{pert}} \uparrow$** | $\Delta_{20,\text{pert}} \uparrow$ | Centroid Acc. $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Adamson** (`CRISPRi`, $n=63$) | **Theorema-Cell-1** | **0.770** | **0.853** | **0.482** | **0.639** | **0.624** |
| | Theorema-Cell-1 *(pre-2019 GO)* | 0.745 | 0.825 | 0.374 | 0.601 | 0.601 |
| | Zo-1 *(published)* | 0.734 | 0.810 | 0.330 | 0.529 | 0.598 |
| | Perturbed mean *(matched null)* | 0.704 | 0.730 | 0.003 | 0.087 | 0.450 |
| **Norman** (`CRISPRa` single-gene, $n=108$) | **Theorema-Cell-1** | **0.564** | 0.658 | **0.363** | **0.351** | 0.558 (`0.682`*) |
| | Theorema-Cell-1 *(pre-2019 GO)* | 0.562 | **0.666** | 0.334 | 0.299 | 0.547 (`0.669`*) |
| | Zo-1 *(published)* | 0.517 | 0.579 | 0.265 | 0.194 | **0.673*** |
| | Perturbed mean *(matched null)* | 0.486 | 0.520 | 0.102 | -0.168 | 0.480 (`0.601`*) |
| **Replogle RPE1** (`CRISPRi` essential, $n=1{,}059$) | **Theorema-Cell-1** *(dual / `--privatize`)* | 0.615 / **0.617** | **0.755** / 0.750 | 0.417 / **0.425** | **0.554** / 0.548 | **0.713** / 0.709 |
| | Theorema-Cell-1 *(pre-2019 GO)* | 0.615 | 0.754 | 0.412 | 0.547 | 0.709 |
| | Zo-1 *(published)* | 0.599 | 0.752 | 0.391 | 0.474 | 0.696 |
| | Perturbed mean *(matched null)* | 0.548 | 0.599 | 0.091 | -0.323 | 0.503 |
| **Replogle K562 GWPS** (`CRISPRi` genome-wide, $n=1{,}362$) | **Theorema-Cell-1** *(dual / `--privatize`)* | 0.444 / **0.452** | **0.708** / 0.706 | 0.365 / **0.376** | **0.589** / 0.583 | **0.695** / 0.690 |
| | Theorema-Cell-1 *(pre-2019 GO)* | 0.442 | **0.708** | 0.362 | 0.583 | 0.692 |
| | Zo-1 *(published)* | 0.423 | 0.615 | 0.309 | 0.506 | 0.684 |
| | Perturbed mean *(matched null)* | 0.297 | 0.485 | 0.071 | -0.187 | 0.502 |

*(\*Norman CentroidAcc reports exact single-gene candidate pool `0.558` and, in parentheses, the all-condition pool including double perturbations `0.682` vs. `Zo-1` `0.673`. On 4-line Replogle–Nadig within-line unseen genes with 0 donors, `Theorema-Cell-1` reaches `+0.105` lift over Mean Shift [`0.489 vs. 0.383`], alongside `CellGemma-E4B`'s published `+0.103` micro-pseudobulk lift.)*

---

### 4. Combinatorial Perturbations — Norman CRISPRa (`GEARS simulation`, Seeds 1–3)

| Norman Combinatorial Regime ($n_{\text{obs}}$) | **Theorema-Cell-1** *(train+val)* | Ours *(pre-2019 GO)* | Ours *(train-only)* | Single-Gene Additive ($\boldsymbol{\delta}_A + \boldsymbol{\delta}_B$) | Mean Shift | CellGemma-E4B *(pub. ref.)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Both Genes Seen** (`combo_seen2`, $n=54$) | **0.916 ± 0.013** | **0.916 ± 0.013** | 0.869 ± 0.042 | 0.914 ± 0.010 | 0.558 | 0.74 ± 0.02 *(MS 0.53)* |
| **One Gene Seen** (`combo_seen1`, $n=146$) | **0.764 ± 0.023** | 0.760 ± 0.022 | 0.751 ± 0.012 | 0.728 ± 0.034 | 0.562 | 0.49 ± 0.02 *(MS 0.46)* |
| **Neither Gene Seen** (`combo_seen0`, $n=25$) | 0.595 ± 0.126 | **0.604 ± 0.102** | 0.575 ± 0.173 | 0.571 ± 0.111 | 0.563 | 0.55 ± 0.03 *(MS 0.48)* |

---

### 5. Genetic Zero-Shot Context Transfer (Replogle 4-Line Holdout, Target Controls Only)

| Zero-Shot Method (Preprint `X_hvg` 2,000-gene panel, $5{,}486$ pairs) | HepG2 ($1{,}278$) | K562 ($1{,}309$) | RPE1 ($1{,}433$) | Jurkat ($1{,}466$) | **4-Line Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `State` zero-shot (`X_hvg`, released scores, matched targets) | 0.170 | 0.187 | 0.163 | 0.184 | 0.176 |
| `Zo-1` Eq. 11 undamped basal ratio ($\gamma = 1.0$, matched local) | 0.362 | 0.326 | 0.333 | 0.301 | 0.330 |
| `State` zero-shot (`SE-600M`, 167M cells, released scores, matched) | 0.398 | 0.322 | 0.379 | 0.321 | 0.355 |
| **`Theorema-Cell-1` (Primary: Nested LOLO-CV Blend)** | **0.431** | **0.344** | **0.461** | **0.343** | **0.395** |
| **`Theorema-Cell-1` (Sensitivity: Fixed 50/50 Blend)** | **0.431** | **0.344** | **0.461** | **0.351** | **0.397** |

---

## Accessing Code & Pre-Fitted Weights

1. **Request instant access (`0 s` automatic approval):** Complete the short research access form at **[`https://huggingface.co/TheoremaAI/theorema-cell-1`](https://huggingface.co/TheoremaAI/theorema-cell-1)**.
2. **Authenticate locally & clone the complete bundle (source code + benchmarks + `safetensors` weights):**
   ```bash
   hf auth login
   git clone https://huggingface.co/TheoremaAI/theorema-cell-1
   cd theorema-cell-1
   uv sync --extra eval --extra hub
   uv pip install -e . --no-deps
   uv run python benchmarks/audit_receipt.py --verify --require-weights
   ```
3. **Run Python inference directly:**
   ```python
   from theorema_cell import BiologicalPriors, PerturbationModel

   priors = BiologicalPriors.load("TheoremaAI/theorema-cell-1", subfolder="weights/priors")
   model = PerturbationModel.from_pretrained("TheoremaAI/theorema-cell-1", subfolder="weights/systema/adamson")

   pred = model.predict_unseen(["DDRGK1", "SEC61A1", "PREB"], priors)
   print("Predicted delta shape:", pred.delta.shape)
   print(f"Confidence scores (calibrated={pred.reliability_is_calibrated}):", pred.reliability.round(3))
   ```

See **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** for full CLI training (`train.py`, `--privatize`), inference (`infer.py`), SHA-256 prior rebuilding, and benchmark replication commands.

---

## Licensing & Provenance Hygiene

All source code, pre-fitted model weights, and derived biological prior packs are distributed under **`CC BY-NC-SA 4.0`** for non-commercial research (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE); for commercial licensing, contact [`team@theorema.ai`](mailto:team@theorema.ai)):

| Component | Pinned Source | License | Leak & Hygiene Controls |
| :--- | :--- | :---: | :--- |
| **Code & Model Checkpoints** | `Theorema-Cell-1` (`src/`, `weights/`) | `CC BY-NC-SA 4.0` | Pure `float32`/`int32` `safetensors` + JSON (`0` pickle files); non-commercial research. |
| **PPI Graph, Ego-Modules & RWR** | `STRING v12.0` (`9606.protein.links.detailed.v12.0`) | `CC BY 4.0` | Restricted to `experimental` + `database` channels ($\ge 0.70$); `textmining` and `coexpression` excluded. |
| **GO Terms (`BP`, `CC`, `MF`)** | EBI GOA Release 249 (`goa_human.gaf.249.gz`) | `CC BY 4.0` | SHA-256 verified; fold-local IDF & Gram centering; all 3 aspects verified under `<= 2018-12-31` temporal cutoff. |
| **Pathway Memberships** | Reactome Release 98 (`UniProt2Reactome.txt`) | `CC0 1.0` / `CC BY 4.0` | SHA-256 verified; fold-local IDF & Gram centering fitted on `train` perturbations only. |
| **Training Screens** | Replogle et al. (2022), Nadig et al. (2025), Adamson et al. (2016), Norman et al. (2019) | `CC BY 4.0` / Public GEO | Non-commercial `CORUM`, `X-Atlas/Orion`, and external pretrained weights are **never** used. |

---

## Limitations & Intended Use

- **Research use only**: Trained on in-vitro cell-line screens; not intended for clinical decision-making or patient-level outcome prediction.
- **Genetic-only scope**: Covers genetic interventions (`CRISPRi`, `CRISPRa`, and combinatorial `A + B` pairs); small-molecule compound–dose screens (e.g., `Tahoe-100M`) are outside this release.
- **Marginal vs. joint cell distributions**: Our coordinatewise iterative decoder targets marginal differential expression and condition-mean conservation rather than higher-order gene–gene covariance shifts or bimodal subpopulations.
- **Low-reliability abstention**: Weak knockdowns near technical measurement noise can yield low per-perturbation correlation; users prioritizing wet-lab candidates should gate on `PredictionResult.reliability` (e.g., top 50% or top 25% confidence tier).

---

## Citation

```bibtex
@article{dousek2026theoremacell1,
  title   = {Beyond Observational Pretraining: Predicting Single-Cell Genetic Perturbations Across Contexts, Unseen Genes, and Combinations with {Theorema-Cell-1}},
  author  = {Dousek, Filip and Walner, Hynek and Elischer, Viliam and Veluscek, Giulia},
  journal = {Preprint},
  year    = {2026},
  url     = {https://huggingface.co/TheoremaAI/theorema-cell-1}
}
```
