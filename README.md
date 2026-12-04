# Syntactic Complexity Profiles of Large Language Model Reasoning Texts

Data, figures, and reproduction scripts for Xinghan Xu and Daohuan Liu, *Syntactic Complexity Profiles of Large Language Model Reasoning Texts: A Dependency-Based Comparison of DeepSeek and Qwen*, submitted to *Data Intelligence* (DI-2026-0748.R1).

## Study sample

DeepSeek-V3.2-Think and Qwen3-Next-80B each generated ten responses per item for 300 items in each language–task condition. The release includes the model-generated reasoning and final responses for all 12,000 sampled generations. The syntactic analysis uses 11,974 retained responses and 300 paired items per condition.

| Condition | Model | Sampled items | Collected responses | Retained responses |
| --- | --- | ---: | ---: | ---: |
| English logical reasoning | DeepSeek | 300 | 3,000 | 2,990 |
| English logical reasoning | Qwen | 300 | 3,000 | 3,000 |
| Chinese factivity inference | DeepSeek | 300 | 3,000 | 2,986 |
| Chinese factivity inference | Qwen | 300 | 3,000 | 2,998 |

## Original benchmarks

The benchmark files and their terms of use are available from the dataset providers. [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0) · [CCL-FIE2025](https://github.com/UM-FAH-Yuan/FIE2025)

- **EN** uses the English machine reading comprehension test split. [Official test file](https://github.com/csitfun/LogiQA2.0/blob/main/logiqa/DATA/LOGIQA/test.txt)
- **ZH** uses the CCL-FIE2025 training split. [Official task repository](https://github.com/UM-FAH-Yuan/FIE2025)

The [sampled item IDs](tables/sample_items.csv) identify each study item in its benchmark. Model-generated outputs may quote or paraphrase portions of their input.

## Files

| Path | Contents |
| --- | --- |
| [responses/](responses/) | Four gzip-compressed JSON Lines files, one per condition and model. Each contains 3,000 model-generated responses, with their reasoning text, final response and screening status. |
| [syntax/response_metrics.csv](syntax/response_metrics.csv) | Eleven dependency-syntactic metrics for each retained response. |
| [syntax/](syntax/) | Four gzip-compressed CSV files containing the archived QuanSyn sentence metrics for retained responses, plus the response- and item-level tables. |
| [syntax/item_metrics.csv](syntax/item_metrics.csv) | Means of the retained responses within each item and model. Used for Table 3, the Figure 2 profiles and the Appendix B regression. |
| [tables/table_1_corpus_counts.csv](tables/table_1_corpus_counts.csv) | Corpus counts and response retention rates by model and condition. |
| [tables/table_3_paired_syntax_comparisons.csv](tables/table_3_paired_syntax_comparisons.csv) | Model means, medians, IQRs, rank-biserial effect sizes, raw Wilcoxon p values and 95% bootstrap confidence intervals for the 22 paired contrasts. |
| [tables/figure_2_radar_values.csv](tables/figure_2_radar_values.csv) | Standardized model profile radii and signed matched-pairs rank-biserial coefficients for the radar plot. The contrast is repeated for both models of a condition because each has its own profile radius. |
| [tables/figure_4_item_inputs.csv](tables/figure_4_item_inputs.csv) | The item-level accuracy and modal-answer consistency used for Figure 4, accompanied by item means from the archived rounded response metrics used for that figure. |
| [tables/figure_4_correlations.csv](tables/figure_4_correlations.csv) | The 88 item-level Pearson coefficients in Figure 4, with raw and FDR-adjusted p values. |
| [tables/appendix_b_sentence_length_controls.csv](tables/appendix_b_sentence_length_controls.csv) | Archived results for the MDD regression and length matching, with additional descriptive diagnostics. |
| [tables/appendix_a_segmentation_sensitivity.csv](tables/appendix_a_segmentation_sensitivity.csv) | Sensitivity of the item-level syntax comparisons to the alternative sentence segmentation rule. |
| [figures/](figures/) | Figures 1–4 in manuscript order. The pipeline diagram is provided as PNG and the three results figures as PNG and PDF. |
| [scripts/](scripts/) | Python scripts for the main statistical analyses and Figures 2–4, with pinned dependencies. |
| [SHA256SUMS](SHA256SUMS) | SHA-256 checksums for the release files. |

## Reproduce the main analyses

Run these commands from the repository root in a Python 3.11 or 3.12 environment.

```sh
python -m pip install -r scripts/requirements.txt
python scripts/reproduce_analysis.py
python scripts/plot_figures.py
```

The scripts write to `reproduced/tables/` and `reproduced/figures/` by default. Both accept `--output` to set the output directory.

- [`reproduce_analysis.py`](scripts/reproduce_analysis.py) recalculates corpus counts, item means, the 22 paired Wilcoxon tests and rank-biserial effect sizes, the radar coordinates, the Appendix B regression with HC1 standard errors, and the 88 Figure 4 correlations. The Figure 4 Benjamini–Hochberg adjustment uses a family of eleven metrics for each condition, model and outcome.
- [`plot_figures.py`](scripts/plot_figures.py) adapts the study's plotting scripts to the public CSV files. Times New Roman is used when available. Font and renderer differences can change the output by a few pixels.

The reproduction starts from the released screening decisions and QuanSyn syntax metrics. Table 3's bootstrap intervals are copied from the archived results and labeled as such. Appendix A's alternative segmentation and Appendix B's matched-subsample estimates are supplied as archived tables.

## Field definitions

- `language`, `model`, and `item_id` identify an item–model observation. Read `item_id` as a string to preserve leading zeroes in Chinese IDs. `round` is the generation index from 1 to 10, and `response_id` joins the response and syntax files.
- In the response files, `response` is the returned final-answer field and `reasoning` is the returned reasoning field. `retained` records inclusion in the syntax analysis, and `screening_flags` records the rule triggered for excluded generations.
- Chinese DeepSeek round 10 item `0172_A` was truncated at the start of a repetition loop and re-parsed. Its response record includes `reasoning_used_for_syntax` alongside the original generation. Its metrics use the archived re-parse export.
- The response-level abbreviations are `mdd` (mean dependency distance), `mhd` (mean hierarchical distance), `mhdd` (mean hierarchical dependency distance), `mtdl` (mean total dependency length), `mth` (mean tree height), `mtw` (mean tree width), `msl` (mean sentence length), `mv` (mean valency), `vk` (variance of dynamic valencies), `hi` (head-initial proportion), and `hf` (head-final proportion).
- In the sentence files, `sentence_index` begins at 1 for each response. `tdl`, `sl`, `th`, and `tw` are total dependency length, sentence length, tree height, and tree width. Sentence-level `hi` and `hf` are arc counts. The response-level table preserves the archived higher-precision values used for the main comparisons, including pooled quantities whose denominators vary by sentence.
- Figure 3 uses the item averages of the archived rounded response metrics, which are also included in `figure_4_item_inputs.csv`. The item outcome rates in that file use each item's retained generations as the denominator.
- A signed rank-biserial coefficient above zero indicates a positive DeepSeek-minus-Qwen contrast. Table 3 uses 300 paired item means in each condition. The nominal 95% intervals are for the effect size, and Bonferroni correction uses 11 tests per condition.

For CSV and JSONL files ending in `.gz`, use a gzip-aware reader such as Python's `gzip.open(path, "rt", encoding="utf-8")`.
