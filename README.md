# Similarity Weighted F1: code, research log and results

Release accompanying the paper *Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation* by Fazlourrahman Balouchzahi, Grigori Sidorov and Ildar Batyrshin. The paper is on arXiv: https://arxiv.org/abs/2612.26974

Similarity Weighted F1 (SW-F1) gives each test item a weight inversely proportional to its summed similarity to the test set, so that an item and its near-copies share one vote. The core implementation is `code/experiments/sw_metrics.py`.

## Contents

| Folder or file | What it holds |
|---|---|
| `research_log.md` | The dated research log: every protocol with its expected outcomes, written before the experiment was run, and the results |
| `code/experiments/` | All analysis scripts, the shared modules and the figure script `paper_figures.py` |
| `code/pilot_tabular/` | The pilot study |
| `notebooks/` | Google Colab notebooks that produce the image predictions and embeddings |
| `experiments/<ID>/` | Per-seed results, summaries, model-level scores and run logs of each experiment; the IDs match Table 1 of the paper |
| `exploratory/` | Analyses run after the recorded experiments, labelled exploratory in the paper |
| `figures/` | The nine figures of the paper as vector PDF |

## Experiments

| ID | RQ | Experiment | Folder | Expected outcomes met |
|---|---|---|---|---|
| E0 | - | Properties of the score (special cases, one-vote cap, duplication) | `experiments/E0/` | 18 of 18 |
| E2 | RQ1 | Near-copies in six tabular test sets; widths 0.4, 1 and a local width | `experiments/E2/` | 3 of 4; 1 in part |
| E2b | RQ1 | Near-copies with the class-aware variant (lambda 0, 0.5, 1) | `experiments/E2b/` | 3 of 3 |
| C0 | RQ1 | Copy width 0.02 against 0.4 on ten tabular sets | `experiments/C0/` | 4 of 4 |
| E2c | RQ1 | Near-copies of CIFAR-10 test images (flip, shift, brightness) | `experiments/E2c/` | 3 of 4 |
| IC | RQ1 | Cosine similarity on Iris | `experiments/IC/` | 3 of 4 |
| IC2 | RQ1 | Cosine similarity on Wine and digits (Iris rerun) | `experiments/IC2/` | 4 of 6; 1 in part |
| E5 | RQ2 | Natural redundancy: KDD Cup 99 duplicate records, repeated hospital visits | `experiments/E5/` | 0 of 2; premise 1 of 2 |
| N1 | RQ2 | Natural exact duplicates (kc1, blood) and ranking on new cases | `experiments/N1/` | 0 of 3; premise 1 of 2 |
| N2 | RQ2 | Overlap with the training data: kc2, breast-w, jm1, mc1 (kc1 and blood recomputed for one table) | `experiments/N2/` | 2 of 4 |
| H0 | RQ3 | Hardness weight with one kernel (toy world) | `experiments/H0/` | 5 of 6 |
| H1 | RQ3 | Two-kernel hardness weight (toy worlds) | `experiments/H1/` | 5 of 5 |
| H2 | RQ3 | Two kernels on the design data (tabular sets, CIFAR-10, Waterbirds) | `experiments/H2/` | 5 of 9 |
| H3 | RQ3 | Hard items: constructed and close model pairs | `experiments/H3/` | 2 of 3 |
| H4 | RQ3 | Choice of the importance function (five candidates, fixed rule) | `experiments/H4/` | selection rule |
| H5a | RQ3 | Independent test of SW-H on four OpenML sets | `experiments/H5a/` | 2 of 6 |
| H5b | RQ3 | Independent test of SW-H on CelebA | `experiments/H5b/` | 1 of 5 |
| Pilot | RQ4 | Pilot: breast cancer with an induced shift, heart disease across four hospitals | `experiments/Pilot/` | 1 of 3 |
| E1 | RQ4 | Synthetic worlds: covariate, class-mix and label shift; copies | `experiments/E1/` | 3 of 6; 2 in part |
| E3a | RQ4 | ACS income: models from California checked in 11 states | `experiments/E3a/` | 0 of 4 |
| E3b | RQ4 | Shifts defined by an input attribute (public coverage, employment, readmission, hypertension) | `experiments/E3b/` | 2 of 3 |
| E3c | RQ4 | SW together with balanced accuracy on the 15 shifted sets | `experiments/E3c/` | 2 of 3 |
| E3d | RQ4 | Class-aware variant on 15 shifted sets not used to choose it | `experiments/E3d/` | 1 of 4 |
| E3e | RQ4 | CIFAR-10 to CIFAR-10.1 and CIFAR-10.2 | `experiments/E3e/` | 1 of 2 |
| E3f | RQ4 | The variant lambda on 30 shifted sets (descriptive) | `experiments/E3f/` | descriptive |
| E3g | RQ4 | Waterbirds: spurious correlation, worst-group accuracy | `experiments/E3g/` | 0 of 3 |

## Reproducing the results

1. Install Python 3.9 and the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. Obtain the data as described in `code/experiments/data/README.md`.
3. Run the scripts from `code/experiments/`. Each script states its usage in its first lines and writes to `results/<name>/`; the README of each experiment folder names its scripts.
4. Image experiments: run the notebook named in the experiment's README on Google Colab with a GPU (`requirements-notebooks.txt`), then pass the folder with the notebook outputs to the analysis script (for example `python3 e3e_cifar.py INDIR OUTDIR`). The image predictions and embeddings are not redistributed here; the notebooks rebuild them.
5. Figures: `python3 paper_figures.py` rebuilds all nine figures from the result files.

Results are means over 20 seeds with 95% bootstrap intervals over seeds. The analysis scripts were run on a laptop CPU.

## License

- Code (`code/`) and notebooks (`notebooks/`): MIT License, see `LICENSE`.
- Results, research log, figures and documentation (`experiments/`, `exploratory/`, `research_log.md`, `figures/` and the README files): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-CC-BY-4.0.md`.
- The data sets used to produce the results keep their own licences and are not redistributed here.

## Citation

```bibtex
@misc{balouchzahi2026similarity,
  title         = {Similarity Weighted {F1}: How Similarity between Objects Affects Model Evaluation},
  author        = {Balouchzahi, Fazlourrahman and Sidorov, Grigori and Batyrshin, Ildar},
  year          = {2026},
  eprint        = {2612.26974},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.26974},
  url           = {https://arxiv.org/abs/2612.26974}
}
```
