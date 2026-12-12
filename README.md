# Inferring Failure Patterns of Autonomous Driving Algorithms from Cross-Model Behavioral Responses

**[Study data and Source Data](https://huggingface.co/datasets/DFI-Research/Driving-Failure-Inference)** · [Reproduction instructions](#reproducing-paper-results) · [Data dictionary](analysis/DATA_DICTIONARY.md) · [Citation](#citation)

## Overview

This is the official code repository for the paper above. It contains the implementation of the proposed method and the scripts for reproducing the figures and tables from the recorded experiments.

Which scenarios will expose a new driving algorithm’s weaknesses, and which driving criteria will it fail? The method uses the responses of previously tested models to select informative scenarios for a new target. The three target algorithms on TJ-iCity are Rule Expert, Pluto Hybrid and DriveRL, the reinforcement learning policy in DriveZero. Pluto Hybrid is also evaluated on nuPlan. PLUTO and CaRL provide the base models for feature interventions.

With 100 of 500 TJ-iCity scenarios tested, the proposed method (TabPFN) identified **63.6% of Pluto Hybrid’s at-fault collision failures**, compared with 50.0% for the low-rank comparator (SVD) and 24.2% for the recorded random sequence.

## Framework

![Study workflow from the construction of reference models to evidence-linked diagnosis](assets/framework.png)

*Figure 1. Cross-model response modeling, target failure inference and behavioral analysis.*

1. **Build the reference library (a–b).** Individual sparse-feature interventions yield 20 PLUTO and 20 CaRL variants. Their closed-loop responses across nine criteria characterize each TJ-iCity scenario.
2. **Select tests for the target (c–d).** Starting with 20 shared scenarios, the predictor ranks untested scenarios for a given criterion. Each batch adds eight measured responses. Ten batches bring the budget to 100 tests per path.
3. **Explain the failures (e–f).** Same-scene comparisons distinguish shared failures from those specific to the target. Five agents coordinate the analysis, interpret the scene and driving behavior, compare reference cases and review the evidence against replay trajectories and measured events.

## Repository Structure

| Path | Role in the study |
|---|---|
| [algorithms/models/sae/](algorithms/models/sae/) | Top-K sparse autoencoder and feature interventions |
| [configs/models/](configs/models/) and [CaRL configurations](algorithms/models/carl_casebook20.json) | Reference model definitions |
| [algorithms/east_scenarios/](algorithms/east_scenarios/), [simulation](algorithms/simulation/) and [planning](algorithms/planning/) | TJ-iCity scenarios, closed-loop execution and Rule Expert |
| [evaluation/](evaluation/) and [response matrices](autodiagnose/matrices/) | HEAD scoring, response assembly and missing observations |
| [algorithms/recommendation/](algorithms/recommendation/) | Initial design, TabPFN, SVD and random selection |
| [nuplan_transfer/](nuplan_transfer/) | Eligibility, selection and simulation adapters for nuPlan |
| [algorithms/diagnosis/](algorithms/diagnosis/) | Case matching and five-agent diagnosis |
| [analysis/](analysis/) and [reproduce.py](reproduce.py) | Controls, statistical analysis, source tables and plots |

## Installation

The analysis runs locally using the archived responses, predictions and selection orders. Place the two repositories side by side as `GitHub/` and `HuggingFace/`. Run all commands from `GitHub/`. If you use a different directory layout, set `NC_DATA_ROOT` to the absolute path of the data repository.

Use Python 3.12 for the CPU analysis. The clean installation was checked with Python 3.12.16, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.6.1 and Matplotlib 3.9.4.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

To customize the default paths, set `data_root`, `output` and `private_root` in [configs/release.json](configs/release.json). Paths are resolved from the checkout. NC_CONFIG selects a different JSON file. NC_DATA_ROOT, NC_OUTPUT and NC_PRIVATE_ROOT override those locations. Analysis requires no private directory. Run Python with assertions enabled. Use separate environments for the simulation stack, TJ-iCity inference and nuPlan inference.

## Data and Model Weights

The [companion dataset](https://huggingface.co/datasets/DFI-Research/Driving-Failure-Inference) contains the response matrices, target scores, test sequences, prediction arrays and diagnostic records. The [Source Data archive](https://huggingface.co/datasets/DFI-Research/Driving-Failure-Inference/blob/main/Source_Data.zip) provides a CSV for each quantitative figure or table. The numerical analysis uses these records directly. The [model manifest](https://huggingface.co/datasets/DFI-Research/Driving-Failure-Inference/blob/main/tjicity/model_manifest.csv) identifies the 40 interventions by base model, sparse dictionary and feature index. It contains no checkpoint tensors. Replaying the published numerical analysis requires no model weights.

- [TJ-iCity pinned distribution](https://huggingface.co/datasets/GALLERVICH/TJ-iCity/tree/939f527720630ba6d43c71f560a598bc7b0a9e4f/releases/20261208/tj-icity) contains TJ-iCity.zip. Run `python -m analysis.verify_scenes /path/to/TJ-iCity.zip` to verify the nested reference archive without unpickling it. The 1,500 files match the experimental inputs.
- [PLUTO](https://github.com/jchengai/pluto) and [CaRL](https://github.com/autonomousvision/CaRL/tree/2677d1477193ecb5eb41ad8d7e4eda78057fd8a9/nuPlan) provide the planner sources. CaRL uses nuplan_51892_1B/model_best.pth. The PLUTO file is pluto_1M_aux_cil.ckpt. Match the model manifest digests. The model manifest pairs each fixed base with the corresponding SAE dictionary and feature index. For DriveRL, verify checkpoint_2400.pt against algorithms/models/target_profiles.json.
- Obtain nuPlan logs and maps directly from the [nuPlan portal](https://nuplan.org/) under its terms. See the [devkit](https://github.com/motional/nuplan-devkit). Use the scenario IDs in nuplan/scene_index.csv. The converted-file digest and first-23-sample check apply to the archived conversion.
- For optional inference use [TabPFN v2 classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) and [regressor](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) under the respective model conditions. The checksums in sequential_testing.py are mandatory. Place tabpfn-v2-classifier-v2_default.ckpt and tabpfn-v2-regressor-v2_default.ckpt in weights/tabpfn under private_root. For nuPlan use [TabPFN 3.5](https://huggingface.co/Prior-Labs/tabpfn_3_5) at the revision and SHA-256 in nuplan/model_versions.json.

<details>
<summary>Verify model weights and run the unit tests</summary>

```sh
python -m pip install -r requirements-check.txt
python -m pytest -q -p no:cacheprovider
python -m analysis.weights
```

The weight check needs a local weights/ tree under private_root following tjicity/model_manifest.csv. It verifies SHA-256, finite base tensors, strict SAE parameter loading and intervention indices. It also checks the optional DriveRL and TabPFN v2 files when present. No checkpoint is downloaded. Use trusted artifacts only.

</details>

## Reproducing Paper Results

### Quick Start

For a first check, reproduce the collision failure coverage curve in Fig. 3a.

```sh
python reproduce.py
```

Open `results/Fig3a.csv`, `results/Fig3a.pdf` or `results/Fig3a.png`. The test objective is no_ego_at_fault_collisions for E015 (Pluto Hybrid). Each series contains eleven points. The three methods share 20 starting scenarios. The subsequent ten batches contain eight distinct additional scenarios each. The ordinate counts the fraction of the 66 known at-fault failures found by each budget. At 100 tests, TabPFN finds 42 (63.6%), SVD finds 33 (50.0%) and the recorded random continuation finds 16 (24.2%). The shaded band is the central 95% hypergeometric reference conditional on the initial set. Its endpoints at 100 tests are 10/66 and 21/66.

The program rebuilds the initial set from historical responses, checks the ranking of each subsequent batch against the stored predictions and regenerates the seeded random order. It then joins the selected IDs to the measured outcomes. The full response table is used for verification and scoring. No unobserved target value enters the acquisition rule. A binary criterion with no known failures has undefined coverage.

### Main Results

Generate the main and supplementary results in one run.

```sh
python reproduce.py --figure all --verify-initial
python -m analysis.diagnosis
python -m analysis.replay_arm --method random
python -m analysis.replay_arm --method svd
```

The first command regenerates 17 CSV files, numerical plots in PDF and PNG, the historical and frozen orders, the case ranking and `results/Source_Data.zip`. It also recomputes the nuPlan initial design. See the [data dictionary](analysis/DATA_DICTIONARY.md). The diagnosis command checks evidence, rankings and role outputs against the recorded review. The two replay commands expose each measured outcome to the selector in acquisition order and verify all 100 selected scenario IDs.

| Figure | Analysis | File under `results/Source_Data/` |
|---|---|---|
| 2 | Behavioral profiles of the 40 reference models | `Fig2.csv` |
| 3 | Failure discovery across target algorithms and test budgets | `Fig3.csv` |
| 4 | Transfer to nuPlan for collision, off-road and completion failures | `Fig4.csv` |
| 5 | Coverage gains over random selection and target-specific failures | `Fig5.csv` |
| 6 | Time-to-collision failures with and without at-fault collisions | `Fig6.csv` |
| 7 | Sequential feedback, frozen ranking and historical failure propensity | `Fig7.csv` |
| 8 | Same-scene behavioral comparisons | `Fig8.csv` |
| 9 | Following distance, speed, contact events and diagnostic review | `Fig9.csv` |

### Supplementary Results

| Material | Analysis | Files under `results/Source_Data/` |
|---|---|---|
| Supplementary Fig. 1 | Six nuPlan objectives | `Fig_S1.csv` |
| Supplementary Fig. 2 | Nine TJ-iCity criteria | `Fig_S2.csv` |
| Supplementary Fig. 3 | Low-rank predictions and selections by round | `Fig_S3.csv` |
| Supplementary Fig. 4 | Paired changes in average precision | `Fig_S4.csv` |
| Supplementary Fig. 5 | Initial collision replay | `Fig_S5.csv` |
| Supplementary Table 1 | Historical failure propensity and proposed method | `Table_S1.csv` |
| Supplementary Table 2 | Matched collision outcomes | `Table_S2.csv` |
| Supplementary Table 3 | Model and numerical settings | `Table_S3.csv` |
| Supplementary Table 4 | Failures and valid outcomes by target and criterion | `Table_S4.csv` |

To regenerate one result, use its filename without the extension. For example, `python reproduce.py --figure Fig_S1` produces the six nuPlan curves and their CSV, and `python reproduce.py --figure Table_S2` produces the paired outcomes. Only `--figure all` rebuilds the complete archive. The plot labels Proposed and Low-rank correspond to the archived TabPFN and SVD methods. Figure 7c compares selection strategies.

Compare your regenerated CSV files with the downloaded archive using `python -m analysis.verify_source`. The plots reproduce the numerical results. The publication also includes illustrations and annotations.

<details>
<summary>Implementation details and experimental settings</summary>

1. **Reference construction.** algorithms/models/sae/model.py implements the Top-K sparse autoencoder and residual-preserving intervention. configs/models/casebook20.json and algorithms/models/carl_casebook20.json specify 20 PLUTO and 20 CaRL interventions. The base weights are fixed. Each recipe suppresses a single feature of the 128-dimensional planning representation or the 256-dimensional policy representation.
2. **Closed-loop measurements.** algorithms/east_scenarios and algorithms/simulation contain TJ-iCity inputs, episode control, adapter bindings and measurement code. algorithms/planning contains Rule Expert. evaluation/ contains the HEAD metric implementation and its archived nuplan-devkit subset. autodiagnose/quality.py converts total scores from points to fractions. autodiagnose/matrices and the input loaders preserve availability. The analysis checks the aggregate score, including the missing-value pattern, on all historical and target rows.
3. **Inference and selection.** algorithms/recommendation/sequential_testing.py implements the shared start, sequential policy and random comparator. Its core/response_predictors.py combines 360 historical measurements and 360 masks. The estimator averages three reference orderings with four estimators per ordering where the labels vary. Single-class and insufficient-observation cases use the recorded calibration rule. Fitting uses only the responses already revealed for that path. The final batch is selected after 92 tests.
4. **Controls.** The low-rank predictor uses four direct and up to four supplementary modes with regularization 4. analysis/source.py reconstructs the historical propensity order and freezes the initial collision ranking for the fixed-order control. Average precision before and after a feedback step is evaluated on the same remaining set.
5. **Transfer.** nuplan_transfer/ contains the recorded eligibility check, initial design, low-rank and TabPFN predictors, ranking and simulation adapters. The response table has 25 reference models and six criteria. Retain scenarios with at least one finite response and 23 contiguous valid ego samples with finite coordinates. The resulting 9,599 scenarios share a 50-scene start. Each of six independent objectives adds 18 batches of 25 for each method. Missing outcomes consume budget. The reported quantity is cumulative failure count.
6. **Diagnosis.** algorithms/diagnosis/matching.py and analysis/source.py support same-scene comparisons. algorithms/diagnosis/five_agents/ contains role instructions, tool permissions, observations, matching, coordination and review. The recorded model identifier is gpt-6.2-sol. Read the archived Chinese outputs for the five roles. analysis/diagnosis.py rechecks the 100 inputs and 4,000 reference comparisons without regenerating prose. The archival workflow starts at the measured evidence snapshot.
7. **Statistics and figure data.** reproduce.py and analysis/ contain the release-specific readers, checks, tabulations and plots.

</details>

<details>
<summary>Optional prediction replay and simulation environments</summary>

The archived predictor environment records Python 3.11.16, torch 2.5.1+cu121, NumPy 1.26.4, SciPy 1.13.1 and scikit-learn 1.6.1. TJ-iCity receipts confirm TabPFN 2.2.1. nuPlan uses package 10.3.0 for TabPFN 3.5 in a separate environment (requirements-nuplan.txt). The replay below needs the v2 files and a compatible torch installation. It can take substantially longer on CPU. It rejects divergent selections and compares prediction values to the archive.

```sh
python -m pip install -r requirements-tj.txt
TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 python -m analysis.replay_arm --method tabpfn --device cpu
```

Native rollouts require the [HEAD environment](https://github.com/HEAD-Project/HEAD-Engine), HEAD_CHECKOUT, MetaDrive 0.4.3, the corresponding planner checkout and trusted model assets. configs/rule_environment.json records the two separate Rule Expert runtimes. evaluation/requirements.txt is the upstream scorer specification. See [third-party notices](THIRD_PARTY_NOTICES.md) for component licences.

Use the extended environment to inspect the input contracts for each stage.

```sh
python -m autodiagnose scenes --help
python -m autodiagnose train-sae --help
python -m autodiagnose simulate --help
python -m autodiagnose measure --help
python -m autodiagnose matrix --help
python -m autodiagnose predict --help
python -m autodiagnose recommend --help
python -m autodiagnose diagnose --help
```

The TJ-iCity analysis uses the 100-test protocol. The reproduction commands select this protocol and read its measured responses from the study data.

</details>

## Citation

Shuo Yang, Yuhang Dai, Jing Min, Meng Li and Yanjun Huang. *Inferring Failure Patterns of Autonomous Driving Algorithms from Cross-Model Behavioral Responses*. Manuscript.

## License

See [Third-party notices](THIRD_PARTY_NOTICES.md) for the upstream licenses. The authors license their original contributions for non-commercial research only. Commercial use requires prior written permission from the respective rights holders. Third-party software, data and models remain subject to their original licenses.
