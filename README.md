# Reliability-First STGNN Benchmark

A research benchmark for spatio-temporal forecasting beyond point accuracy.

<p align="center">
  <a href="https://doi.org/10.1109/ACCESS.2026.3752584"><img alt="Paper in IEEE Access, 2026" src="https://img.shields.io/badge/IEEE_Access-2026-00629B?style=flat-square"/></a>
  <a href="https://github.com/Hussein-Ahmad-Ahmad/Reliability-First-STGNN-Benchmark/actions/workflows/verify.yml"><img alt="Artifact checks" src="https://github.com/Hussein-Ahmad-Ahmad/Reliability-First-STGNN-Benchmark/actions/workflows/verify.yml/badge.svg?branch=main"/></a>
  <a href="https://github.com/Hussein-Ahmad-Ahmad/Reliability-First-STGNN-Benchmark/tree/v1.4.4"><img alt="Benchmark snapshot v1.4.4" src="https://img.shields.io/badge/benchmark-v1.4.4-00897b?style=flat-square"/></a>
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/license-MIT-67717d?style=flat-square"/></a>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/ACCESS.2026.3752584">Read the paper</a> &nbsp; | &nbsp;
  <a href="#benchmark-results">Results</a> &nbsp; | &nbsp;
  <a href="#getting-started">Get started</a> &nbsp; | &nbsp;
  <a href="#repository-guide">Artifacts</a> &nbsp; | &nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="figures/readme/benchmark.gif" width="100%" alt="Reliability-first STGNN benchmark: traffic forecasting beyond point accuracy"/>
</p>

## Overview

**7 model configurations. 3 traffic datasets. 63 point-forecast runs.**

This repository accompanies [*Reliability-First Spatio-Temporal Graph Forecasting: A Survey and Traffic-Domain Benchmark for Calibration, Robustness, and Explanation Diagnostics*](https://doi.org/10.1109/ACCESS.2026.3752584), published in **IEEE Access**, volume 14, pages 181314-181344, 2026.

The benchmark evaluates D2STGNN, STAEformer, MegaCRN, MTGNN, STID, STNorm and STGCN-Cheb on **METR-LA, PEMS-BAY and PEMS04**, with training seeds **43, 44 and 45**.

| Evaluation | Evidence |
|---|---|
| **Accuracy** | Multi-horizon errors, seed variation and moving-block bootstrap comparisons |
| **Uncertainty** | Empirical coverage and interval width for pooled and per-horizon conformal calibration |
| **Robustness** | Sensor-input zero-ablation with fixed masks and a checkpoint-by-mask subset |
| **Explanations** | Sensor rankings, attribution records and reference-degree-controlled input ablation |
| **Compute** | Parameter counts, forward-cost estimates and execution-context records |

Reliability diagnostics cover the documented model subsets and dataset-specific pipelines, not a fully crossed comparison of every method on every dataset.

## Benchmark Results

Mean test MAE across three seeds. **Lower is better; bold marks the best value within each dataset.**

| Model | METR-LA | PEMS-BAY | PEMS04 |
|---|---:|---:|---:|
| D2STGNN | **2.878** | **1.513** | 18.393 |
| STAEformer | 2.942 | 1.573 | **18.222** |
| MegaCRN | 3.011 | 1.551 | 18.819 |
| MTGNN | 3.021 | 1.591 | 19.059 |
| STID | 3.119 | 1.563 | 18.419 |
| STNorm | 3.132 | 1.603 | 19.042 |
| STGCN-Cheb | 3.137 | 1.702 | 19.963 |

[Explore full results and protocol details](RESULTS.md), including uncertainty, robustness, explanation and compute records.

<details>
<summary><strong>View benchmark figures</strong></summary>
<br/>

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>Point Forecasting</h4>
      <img src="figures/results/cross_dataset_mae.png" width="100%" alt="Mean test MAE across three seeds for seven configurations on three traffic datasets"/>
      <p>Model rankings vary across datasets.</p>
    </td>
    <td width="50%" valign="top">
      <h4>Horizon-Wise Calibration</h4>
      <img src="figures/results/horizon_coverage.png" width="100%" alt="Empirical coverage by forecast horizon for pooled and per-horizon calibration"/>
      <p>Aggregate coverage can conceal horizon-specific differences.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Sensor Zero-Ablation</h4>
      <img src="figures/results/checkpoint_mask_variability.png" width="100%" alt="Checkpoint-mean and mask-mean dispersion across 14 evaluated cells"/>
      <p>Checkpoint and mask variability are reported for the tested subset.</p>
    </td>
    <td width="50%" valign="top">
      <h4>Explanation Diagnostics</h4>
      <img src="figures/results/degree_matched_fidelity.png" width="100%" alt="Selected sensor sets compared with uniform-random and reference-degree controls"/>
      <p>Input-ablation responses are protocol-specific, not causal attribution.</p>
    </td>
  </tr>
</table>

</details>

## Getting Started

Use **Python 3.9** for the pinned verification dependencies below.

```bash
git clone https://github.com/Hussein-Ahmad-Ahmad/Reliability-First-STGNN-Benchmark.git
cd Reliability-First-STGNN-Benchmark

python -m pip install numpy==1.24.4
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python scripts/verify_release.py --expect-tests 31
python results/supporting_records/verify_records.py
```

These checks verify public-file integrity and compact-result consistency. They do not repeat model training or regenerate every historical experiment.

The numerical benchmark is frozen at [**v1.4.4**](https://github.com/Hussein-Ahmad-Ahmad/Reliability-First-STGNN-Benchmark/tree/v1.4.4). The current main branch also includes supporting tables and technical records. See the [verification guide](REPRODUCIBILITY_CHECK.md) for a clean-clone check of the frozen snapshot, and [environment.yml](environment.yml) and [requirements.txt](requirements.txt) for the broader training environment.

## Repository Guide

| Material | Location |
|---|---|
| Results and protocol notes | [Results guide](RESULTS.md) and [compact records](results/) |
| Configurations and model code | [Configurations](configs/), [models](models/) and [BasicTS framework](framework/) |
| Experiment and analysis utilities | [Scripts](scripts/) and [pipelines](pipelines/) |
| Figures and source records | [Result figures](figures/results/) and [plot inventory](results/release/plot_index.json) |
| Supporting evidence | [Tables S1-S2 and technical records](results/supporting_records/README.md) |
| Verification | [Reproducibility guide](REPRODUCIBILITY_CHECK.md) and [SHA-256 manifest](ARTIFACT_MANIFEST.sha256) |
| Machine-readable citation | [CITATION.cff](CITATION.cff) |

## Reproducibility and Scope

Code, configurations, compact results, figure sources and literature-coding records are public. Large traffic prediction arrays and trained checkpoints are not distributed here. Training and array-dependent post-processing require the original datasets and the relevant retained inputs.

The repository supports source inspection, compact-record verification and protocol-level retraining. Diagnostic coverage and interpretation limits are documented in the [results guide](RESULTS.md) and [supporting records](results/supporting_records/README.md).

## Citation

If you use this benchmark, please cite:

H. A. Ahmad, S. K. Mortazavi, T. Benarbia, F. Al Machot, and K. Kyamakya, "Reliability-First Spatio-Temporal Graph Forecasting: A Survey and Traffic-Domain Benchmark for Calibration, Robustness, and Explanation Diagnostics," *IEEE Access*, vol. 14, pp. 181314-181344, 2026, doi: [10.1109/ACCESS.2026.3752584](https://doi.org/10.1109/ACCESS.2026.3752584).

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@article{ahmad2026reliability,
  author  = {Ahmad, Hussein Ahmad and Mortazavi, Seyyed Kasra and
             Benarbia, Taha and Al Machot, Fadi and Kyamakya, Kyandoghere},
  title   = {Reliability-First Spatio-Temporal Graph Forecasting: A Survey and
             Traffic-Domain Benchmark for Calibration, Robustness, and
             Explanation Diagnostics},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {14},
  pages   = {181314--181344},
  doi     = {10.1109/ACCESS.2026.3752584},
  url     = {https://doi.org/10.1109/ACCESS.2026.3752584}
}
```

</details>

## License

Code is available under the [MIT License](LICENSE).
