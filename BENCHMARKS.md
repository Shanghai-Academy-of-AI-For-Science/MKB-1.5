# MKB-1.5 (神珍1.5) evaluation

**Snapshot:** MKB-1.5 uses Step 600 + A2 EMA100. The “397B Step 600” columns report this release’s unchanged understanding and general branches. The 2,493 molecular generation examples use the combined model with the new decoder. A packaged-model smoke test is not a full benchmark rerun.

**Reading the tables:** 8B replay uses historical MKB predictions or audited historical results, not a new 8B training run. Published 8B values come from the [MKB report](https://arxiv.org/abs/2607.20557). Stage 1 means the combined four-modality system before language-model updates. Original 397B means the unmodified general backbone. Values are multiplied by 100 unless marked RMSE. Higher is better except for RMSE. A dash means no comparable completed result, never zero.

**Scope:** The tables cover the tasks in Tables 6, 8 and 9 of the 8B report and eight of eleven general scores from Table 11 for MKB-1.5. We do not substitute local property averages for the Table 7 MoleHB or ADMET protocols. No comparable result is claimed for RNA generation or the 8B cross-modal generation examples. Weather forecasting and medical segmentation are outside this checkpoint's scope.

## Biological understanding

| Task | Metric | Rows | 8B published | 8B replay | 397B Stage 1 | 397B Step 600 |
|---|---|---:|---:|---:|---:|---:|
| EMP | MCC | 28,741 | 71.99 | 72.00 | 73.60 | 73.49 |
| PD300 | MCC | 11,840 | 91.17 | 91.18 | 91.18 | 91.17 |
| CPD | MCC | 11,840 | 66.35 | 66.36 | 66.62 | 67.14 |
| TB-H | MCC | 5,000 | 54.01 | 54.09 | 53.35 | 53.43 |
| TB-M | MCC | 10,005 | 65.91 | 65.89 | 66.12 | 65.82 |
| EA | Pearson | 82,372 | 52.64 | 52.47 | 55.78 | 55.84 |
| EPI | MCC | 308 | −0.03 | −3.06 | 3.45 | 3.19 |
| ncRNA | Accuracy | 2,600 | 91.46 | 91.69 | 93.96 | 93.54 |
| APA | R² | 49,755 | 79.87 | 79.90 | 84.01 | 84.12 |
| MRL | R² | 7,600 | 35.54 | 35.49 | 33.19 | 32.91 |
| PRS | R² | 27,462 | 25.99 | 26.03 | 35.13 | 38.52 |
| Modif | Macro AUROC | 1,200 | 96.03 | 96.04 | 96.13 | 96.13 |
| CRI-On | Spearman | 416 | 28.76 | 28.02 | 30.24 | 31.43 |
| Sta | Spearman | 12,851 | 70.63 | 70.58 | 69.15 | 68.98 |
| Flu | Spearman | 27,217 | 70.12 | 70.15 | 68.59 | 68.36 |
| Ther | Spearman | 1,359 | 46.37 | 46.64 | 53.90 | 53.42 |
| EC | Mean set F1 | 1,919 | 68.65 | 69.25 | 68.70 | 68.55 |
| Sol | Accuracy | 2,001 | 67.26 | 66.97 | 66.52 | 66.02 |
| AAN | MCC | 3,301 | 42.96 | 42.77 | 54.84 | 55.57 |
| RPI | MCC | 4,166 | 76.49 | 76.39 | 86.20 | 85.87 |
| **Bio20** | **Task mean** | **291,953** | **60.11** | **59.94** | **62.53** | **62.67** |

Step 600 scores higher than the 8B replay on 12 of 20 tasks. The mean is computed before rounding, with one vote per task. Its gain over Stage 1 is 0.14 points, driven largely by PRS; this is not evidence that every task improved. The published 8B mean is 60.11 (Table 6), not the replay mean. In particular, the original table prints EPI as −0.03; replaying MCC on the ×100 scale gives −3.06. We do not silently replace the published number.

- MRL had 15, 4 and 5 unparseable outputs for 8B replay, Stage 1 and Step 600. The corresponding scored counts are 7,585, 7,596 and 7,595. The paper labels EC as Fmax; the replay and both 397B columns use per-sample set F1, not a threshold sweep. Modif averages 13 one-vs-rest AUROCs.
- A split audit found identical sequence inputs for 28,697 of 28,741 EMP rows, but no identical EMP input-plus-question pairs. Across the 25 audited tasks, 141 test rows matched both input and question. EPI was not used in the audited DNA training mix. These results use the original splits; they do not establish generalization to unseen sequences.

## Small-molecule understanding

| Task | Metric | Rows | 8B published | 8B replay | 397B Stage 1 | 397B Step 600 |
|---|---|---:|---:|---:|---:|---:|
| BBBP | Accuracy | 197 | 96.95 | 96.95 | 96.45 | 93.91 |
| ClinTox | Accuracy | 144 | 92.36 | 92.36 | 91.67 | 90.97 |
| HIV | Accuracy | 4,106 | 97.00 | 96.54 | 96.61 | 95.54 |
| SIDER | Accuracy | 2,860 | 71.00 | 71.26 | 71.85 | 72.10 |
| **Four-task mean** | **Accuracy** | **7,307** | — | **89.28** | **89.15** | **88.13** |
| ESOL | Normalized RMSE ↓ | 112 | 0.550 | 0.5615 | 0.6014 | 0.6532 |
| Lipophilicity | Normalized RMSE ↓ | 420 | 0.628 | 0.6220 | 0.6113 | 0.6251 |

Accuracy pools rows within each task; the mean weights each classification task equally. Class imbalance makes accuracy alone a poor measure of minority-class performance. RMSE uses normalized, rounded targets. No calibration or decoder-generated answer is used for these six tasks.

### Classification diagnostics

The majority baseline always predicts the more frequent test label. Recall is for label 1. Balanced accuracy averages recall and specificity. AUROC and average precision (AP) use the saved teacher-forced probability of label 1, not a threshold selected on this test set. SIDER pools molecule–property rows; these are not 2,860 independent molecules.

| Task | Majority accuracy | Step 600 positives recovered | Recall | Specificity | Balanced accuracy (Stage 1 → Step 600) | AUROC (Stage 1 → Step 600) | AP (Stage 1 → Step 600) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BBBP | 69.04 | 133/136 | 97.79 | 85.25 | 94.71 → 91.52 | 96.91 → 96.19 | 97.81 → 96.42 |
| ClinTox | 93.06 | 5/10 | 50.00 | 94.03 | 67.76 → 72.01 | 76.49 → 82.20 | 38.31 → 45.34 |
| HIV | 96.74 | 46/134 | 34.33 | 97.61 | 67.24 → 65.97 | 73.64 → 71.70 | 27.79 → 22.91 |
| SIDER | 58.95 | 1,413/1,686 | 83.81 | 55.28 | 71.01 → 69.54 | 77.23 → 77.22 | 81.29 → 81.27 |

Step 600 accuracy is below the majority baseline on ClinTox and HIV. ClinTox has only ten positives. See [metrics.json](metrics.json) for confusion counts and MCC. These diagnostics do not change the original predictions or the four-task mean.

## Text-to-molecule generation

| Metric | 8B published | 8B replay | 397B Step 600 + A2 EMA100 |
|---|---:|---:|---:|
| Validity | 89.09 | 88.93 | 89.41 |
| Exact match | 22.22 | 22.82 | 25.51 |
| Morgan FTS | 61.96 | 61.36 | 64.08 |
| Character BLEU | — | 82.05 | 83.42 |
| MACCS FTS | — | 77.39 | 79.83 |
| RDK FTS | — | 68.79 | 71.58 |

The two replay-compatible columns use the same SMolInstruct test file and scorer. In the native TP8 evaluation all eight ranks produced identical prediction hashes. Greedy decoding used prompt-only inputs, batch size 32, a 226-token vocabulary and a 512-token limit. Of 2,493 predictions, 2,229 were valid, 636 matched exactly, 264 were invalid, none were empty and 13 lacked a stop token. Exact match accepts canonical SMILES or InChI agreement. Fingerprint Tanimoto similarity includes invalid outputs as zero; Morgan uses radius 2 and 2,048 bits.

A2 used 55,560 training rows and 937 validation rows. The epoch-100 EMA endpoint is distinct from the epoch-70 validation winner. The test set was repeatedly examined during development, including comparisons between endpoints. These results are exploratory, not a blind test or a significance claim.

No two of the three decoder splits shared an exact user prompt or an exact target SMILES string. The 2,493 test rows contained 2,492 distinct user prompts and 2,482 distinct targets. This is a string comparison, not a chemical similarity, scaffold or pretraining contamination audit. The single-example CLI reproduces all 2,493 input token sequences; batching and hardware may still change outputs. The CLI rejects unfinished generations, whereas the benchmark retained them in the denominator.

## General benchmarks

| Benchmark | Metric | 8B published | Original 397B | 397B Step 600 |
|---|---|---:|---:|---:|
| MMLU-Pro | 5-shot accuracy | 73.31 | 86.44 | 87.04 |
| AIME 2025 | Accuracy, 30 questions | 46.67 | 76.67 | 83.33 |
| IFBench | Strict prompt accuracy, 300 | 32.33 | 26.33 | 26.00 |
| ScreenSpot V2 | Accuracy, 1,272 | 92.30 | 86.64 | 86.71 |
| RefCOCO-avg | Eight splits, IoU ≥ 0.5 | 88.00 | 87.43 | 87.83 |
| OCRBench V2 ENG | English score | 57.40 | 58.61 | 58.45 |
| OCRBench V2 CHN | Chinese score | 63.90 | 40.50 | 40.85 |
| MMMU-Pro | Mean of Standard10 and Vision | 57.60 | 79.25 | 79.54 |
| IMO-Answer-Bench | avg@8 | 34.94 | — | — |
| SArena Icon | Icon score | 71.49 | 66.56 | — |
| LiveCodeBench V6 | pass@1 | 50.43 | — | — |

Compare the two 397B columns to assess retention. 8B Table 11 is context only: model templates, inference backends and some graders differ. MMLU-Pro is not MMLU. With the historical parser, the scores are 10,400 and 10,473 correct out of 12,032, a difference of +0.61 percentage points before rounding. The alternate explicit parser yields 87.67 and 88.01. We keep the historical parser for both models. AIME improved by two questions. RefCOCO averages eight split accuracies over 57,457 rows. Both OCR scores use the same 10,000-row evaluation.

With the historical parser, 10,136 MMLU-Pro items were correct for both 397B models and 1,295 wrong for both. Step 600 gained 337 and lost 264. The historical seeded fallback guessed two unparsed Step 600 answers, both incorrectly; the original backbone needed none. This paired comparison is descriptive: we inspected multiple checkpoints and did not estimate variation across inference seeds.

MKB-1.5 answered 1,400 of 1,730 Standard10 questions and 1,352 of 1,730 Vision questions correctly on MMMU-Pro. We average the two split accuracies before rounding.

The SArena Icon backbone score includes all 6,013 cases in each of the text-to-SVG and image-to-SVG tasks. We rendered the saved predictions after restoring a missing Cairo dependency. The evaluator used its black-image fallback for 2,312 and 2,798 cases respectively, including missing, invalid or timed-out SVGs. No MKB-1.5 score is reported for this task yet.

Only completed results are reported. Generating code answers without isolated scoring is not a LiveCodeBench result.
