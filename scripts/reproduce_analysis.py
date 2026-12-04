"""Recompute the main statistics from the public study data."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
METRICS = ["mdd", "mhd", "mhdd", "mtdl", "mth", "mtw", "msl", "mv", "vk", "hi", "hf"]
ITEM_KEYS = ["language", "model", "item_id"]
CONDITIONS = {"EN": "English", "ZH": "Chinese"}


def corpus_counts():
    """Summarize collected and retained responses by condition and model."""
    samples = pd.read_csv(TABLES / "sample_items.csv", dtype={"item_id": str})
    rows = []
    retained_ids = set()
    for path in sorted((ROOT / "responses").glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            responses = pd.DataFrame(json.loads(line) for line in handle)
        language, model = responses[["language", "model"]].drop_duplicates().iloc[0]
        sample = samples.loc[samples["language"] == language]
        if set(responses["item_id"]) != set(sample["item_id"]):
            raise ValueError(f"{path.name} does not cover the published item sample.")
        if responses.duplicated(["item_id", "round"]).any():
            raise ValueError(f"{path.name} has duplicate item and round combinations.")
        kept = responses.loc[responses["retained"]]
        retained_ids.update(kept["response_id"])
        rows.append({
            "language": language,
            "dataset": sample["dataset"].iloc[0],
            "model": model,
            "sampled_items": len(sample),
            "collected": len(responses),
            "retained": len(kept),
            "excluded": len(responses) - len(kept),
            "retention_rate": len(kept) / len(responses),
        })
    return pd.DataFrame(rows), retained_ids


def paired_syntax(items):
    """Use item means paired across models within each language–task condition."""
    rows = []
    for language, data in items.groupby("language"):
        deepseek = data[data["model"] == "deepseek"].set_index("item_id")
        qwen = data[data["model"] == "qwen"].set_index("item_id")
        if not deepseek.index.is_unique or not qwen.index.is_unique:
            raise ValueError(f"Duplicate item means in {language}.")
        if set(deepseek.index) != set(qwen.index):
            raise ValueError(f"Unpaired item IDs in {language}.")
        qwen = qwen.reindex(deepseek.index)
        for metric in METRICS:
            ds, qw = deepseek[metric], qwen[metric]
            differences = (ds - qw).to_numpy()
            nonzero = differences[differences != 0]
            ranks = stats.rankdata(abs(nonzero), method="average")
            rank_biserial = (ranks @ np.sign(nonzero)) / ranks.sum()
            wilcoxon = stats.wilcoxon(
                differences, zero_method="wilcox", correction=False,
                alternative="two-sided", method="asymptotic",
            )
            p_value = wilcoxon.pvalue
            rows.append({
                "Condition": CONDITIONS[language],
                "Indicator": metric.upper(),
                "N_items": len(ds),
                "N_responses_DeepSeek": deepseek["n_retained"].sum(),
                "N_responses_Qwen": qwen["n_retained"].sum(),
                "Mean_DeepSeek": ds.mean(),
                "Mean_Qwen": qw.mean(),
                "Median_DeepSeek": ds.median(),
                "Median_Qwen": qw.median(),
                "IQR_DeepSeek": stats.iqr(ds),
                "IQR_Qwen": stats.iqr(qw),
                "Mean_Difference": differences.mean(),
                "rrb": rank_biserial,
                "P": p_value,
                "P_Bonferroni": min(len(METRICS) * p_value, 1.0),
                "Bonferroni_alpha": 0.05 / len(METRICS),
            })
    archived_intervals = pd.read_csv(TABLES / "table_3_paired_syntax_comparisons.csv")
    archived_intervals = archived_intervals.rename(
        columns={"CI_low": "CI_low_archived", "CI_high": "CI_high_archived"}
    )
    keys = ["Condition", "Indicator"]
    interval_columns = ["CI_low_archived", "CI_high_archived"]
    return pd.DataFrame(rows).merge(
        archived_intervals[keys + interval_columns], how="left", on=keys, validate="one_to_one"
    )


def length_control(items):
    """Fit the Appendix B item-level OLS model with HC1 standard errors."""
    rows = []
    terms = ["intercept", "model_Qwen", "MSL_centred", "model_Qwen_x_MSL"]
    for language, data in items.groupby("language"):
        pooled_msl = data["msl"].mean()
        centered = data["msl"].to_numpy() - pooled_msl
        qwen = data["model"].eq("qwen").to_numpy(dtype=float)
        response = data["mdd"].to_numpy()
        design = np.column_stack([np.ones(len(data)), qwen, centered, qwen * centered])
        beta = np.linalg.lstsq(design, response, rcond=None)[0]
        residuals = response - design @ beta
        n_obs, n_params = design.shape
        residual_df = n_obs - n_params
        weighted_design = design * residuals[:, None]
        xtx_inv = np.linalg.inv(design.T @ design)
        covariance_hc1 = (
            n_obs / residual_df * xtx_inv @ weighted_design.T @ weighted_design @ xtx_inv
        )
        standard_errors = np.sqrt(np.diag(covariance_hc1))
        p_values = 2 * stats.t.sf(abs(beta / standard_errors), residual_df)
        r_squared = 1 - (residuals @ residuals) / np.square(response - response.mean()).sum()
        for term, estimate, error, p_value in zip(terms, beta, standard_errors, p_values):
            rows.append({
                "Condition": CONDITIONS[language],
                "Term": term,
                "Estimate": estimate,
                "HC1_SE": error,
                "P": p_value,
                "R2": r_squared,
                "N": n_obs,
                "Pooled_MSL": pooled_msl,
            })
    return pd.DataFrame(rows)


def radar_values(items, comparisons):
    """Scale model means using the pooled item-level distribution."""
    rows = []
    for language, data in items.groupby("language"):
        pooled = data[METRICS]
        location = pooled.mean()
        scale = pooled.std(ddof=0)
        if (scale == 0).any():
            raise ValueError(f"A radar metric has zero variance in {language}.")
        effects = comparisons.loc[comparisons["Condition"] == CONDITIONS[language]]
        effects = effects.set_index("Indicator")["rrb"]
        for model, observations in data.groupby("model"):
            z_scores = (observations[METRICS].mean() - location) / scale
            for metric, radius in ((z_scores + 1.5) / 3).clip(0, 1).items():
                rows.append({
                    "language": language,
                    "model": model,
                    "metric": metric.upper(),
                    "profile_radius": radius,
                    "signed_rank_biserial": round(effects[metric.upper()], 4),
                })
    return pd.DataFrame(rows)


def outcome_correlations():
    """Reproduce Figure 4 using the published item-level inputs for that figure."""
    observations = pd.read_csv(TABLES / "figure_4_item_inputs.csv", dtype={"item_id": str})
    rows = []
    for (language, model), data in observations.groupby(["language", "model"]):
        for panel in ["accuracy", "consistency"]:
            coefficients = [stats.pearsonr(data[metric], data[panel]) for metric in METRICS]
            adjusted = stats.false_discovery_control([result.pvalue for result in coefficients])
            for metric, result, q_value in zip(METRICS, coefficients, adjusted):
                rows.append({
                    "language": language,
                    "model": model,
                    "metric": metric.upper(),
                    "panel": panel,
                    "unit": "item",
                    "n": len(data),
                    "r": result.statistic,
                    "p": result.pvalue,
                    "q_fdr": q_value,
                    "significant_fdr": q_value < 0.05,
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "tables")
    output = parser.parse_args().output
    counts, retained_ids = corpus_counts()
    responses = pd.read_csv(ROOT / "syntax" / "response_metrics.csv", dtype={"item_id": str})
    if not responses["response_id"].is_unique or set(responses["response_id"]) != retained_ids:
        raise ValueError("The syntactic metrics must cover all and only the retained responses.")
    grouped = responses.groupby(ITEM_KEYS)
    items = grouped[METRICS].mean().join(grouped.size().rename("n_retained")).reset_index()
    comparisons = paired_syntax(items)

    outputs = {
        "table_1_corpus_counts.csv": counts,
        "item_metrics.csv": items[ITEM_KEYS + ["n_retained"] + METRICS],
        "table_3_paired_syntax_comparisons.csv": comparisons,
        "appendix_b_hc1_regression.csv": length_control(items),
        "figure_2_radar_values.csv": radar_values(items, comparisons),
        "figure_4_correlations.csv": outcome_correlations(),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, result in outputs.items():
        result.to_csv(output / name, index=False)
        print(output / name)


if __name__ == "__main__":
    main()
