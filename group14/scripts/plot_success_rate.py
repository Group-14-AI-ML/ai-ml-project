"""Plot descriptive success-rate summaries with pandas."""

from itertools import combinations
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = Path("group14/data/master/runs_master_v3.csv")
PLOT_DIR = Path("group14/plots")
TARGET_COLUMN = "eval_success_rate"
FILTER_COLUMN = "use_for_reward"
FACTOR_NAMES = ["learning_rate", "batch_size", "buffer_size"]
NUMERIC_COLUMNS = FACTOR_NAMES + [TARGET_COLUMN]
MEAN_COLOR = "#4C72B0"
IMPORTANCE_COLOR = "#55A868"
PLOT_TITLES = {
    "learning_rate": "Mean success rate by learning rate",
    "batch_size": "Mean success rate by batch size",
    "buffer_size": "Mean success rate by buffer size",
}

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11}
)


def load_runs() -> pd.DataFrame:
    """Load, clean, filter, and convert the master CSV."""

    # Read the CSV (while filling the Null values with "")
    # then strip whitespace from column names
    frame = pd.read_csv(CSV_PATH, dtype=str).fillna("")
    frame.columns = frame.columns.str.strip()

    # Strip whitespace from all string values
    for column in frame.columns:
        frame[column] = frame[column].str.strip()

    # Filter only the rows where "use_for_reward" is True
    frame = frame[frame[FILTER_COLUMN] == "True"].copy()

    # Convert every numeric column to a numeric type
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame

def build_configuration_means(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one mean success rate per configuration."""

    # Group by the ["learning_rate", "batch_size", "buffer_size"]
    # then compute the mean based on "eval_success_rate"
    # then rename the column to "mean_success_rate" for clarity
    return (
        runs.groupby(FACTOR_NAMES, as_index=False)[TARGET_COLUMN]
        .mean()
        .rename(columns={TARGET_COLUMN: "mean_success_rate"})
    )

def get_average_success_rate(runs: pd.DataFrame, column: str) -> float:
    """Return the average success rate across all runs."""

    # Calculate the mean of the specified column
    return runs[column].mean()

def summarize_factor(
    configuration_means: pd.DataFrame, factor_name: str
) -> pd.DataFrame:
    """Summarize configuration means for one factor."""

    # Group by one factor: learning_rate, batch_size, or buffer_size,
    # then calculate the mean of mean_success_rate and the number of
    # configurations for that factor.
    return (
        configuration_means.groupby(factor_name)["mean_success_rate"]
        .agg(mean_success_rate="mean", n_config="count")
        .reset_index()
    )


def compute_ranges(
    summaries: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Return the range of factor means for each factor."""

    # For each ["learning_rate", "batch_size", "buffer_size"] we take
    # the max, then the min, then we calculate the range (max - min)
    # and add the value to a dictionary with the factor name as the key
    ranges = {}
    for factor_name in FACTOR_NAMES:
        values = summaries[factor_name]["mean_success_rate"]
        ranges[factor_name] = values.max() - values.min()
    return ranges


def find_twin_pairs(
    configuration_means: pd.DataFrame,
) -> dict[str, list[float]]:
    """Collect absolute differences from one-factor twin pairs."""

    # Convert the DataFrame to a list of dictionaries 
    # where each dictionary is one configuration
    configurations = configuration_means.to_dict("records")

    # Create a dictionary where we'll append the absolute differences
    # for each ["learning_rate", "batch_size", "buffer_size"] where
    # only one factor changes between two configurations
    differences = {}
    for factor_name in FACTOR_NAMES:
        differences[factor_name] = []

    # With comnbinations we iterate over every pair of configurations
    # then we append in changed every factor that is different between the two configurations
    # and we calculate the abs difference in mean_success_rate and append it to the list for that factor
    # only if exactly one factor changed between the two configurations
    for first, second in combinations(configurations, 2):
        changed: list[str] = []
        for factor_name in FACTOR_NAMES:
            if first[factor_name] != second[factor_name]:
                changed.append(factor_name)
        if len(changed) != 1:
            continue
        difference = abs(
            first["mean_success_rate"] - second["mean_success_rate"]
        )
        differences[changed[0]].append(difference)
    return differences


def summarize_twin_pairs(
    twin_differences: dict[str, list[float]],
) -> list[dict]:
    """Return twin-pair summaries sorted by mean difference."""

    # For each ["learning_rate", "batch_size", "buffer_size"] 
    # calculate the mean of the absolute differences
    # (calculated in find_twin_pairs) and the number of pairs for that factor
    summary = []
    for factor_name in FACTOR_NAMES:
        differences = twin_differences[factor_name]
        summary.append(
            {
                "factor_name": factor_name,
                "mean_difference": mean(differences) if differences else 0.0,
                "pair_count": len(differences),
            }
        )
    # Sort the summary by mean_difference in descending order and return it
    return sorted(
        summary, key=lambda row: row["mean_difference"], reverse=True
    )


def format_number(value: float) -> str:
    """Format an integer-like number without a decimal part."""
    if value == int(value):
        return str(int(value))
    return str(value)


def plot_factor_summaries(
    summaries: dict[str, pd.DataFrame],
) -> None:
    """Save one bar chart per factor."""

    # For each ["learning_rate", "batch_size", "buffer_size"] we take
    # the summary, then from it the mean_success_rate
    # then we create the labels for the x-axis with labeles
    # then we create the annotations for the bars with the mean_success_rate and the number of config
    # then we create the bar chart and save it to a file
    for factor_name in FACTOR_NAMES:
        summary = summaries[factor_name]
        values = summary["mean_success_rate"].tolist()

        labels = []
        for value in summary[factor_name]:
            labels.append(format_number(value))

        annotations = []
        for mean_rate, count in zip(values, summary["n_config"]):
            annotations.append(f"{mean_rate:.3f}\nn={count}")

        figure, axis = plt.subplots(figsize=(7, 4.5))
        bars = axis.bar(
            labels,
            values,
            color=MEAN_COLOR,
            edgecolor="white",
            linewidth=0.6,
        )
        axis.bar_label(bars, labels=annotations, padding=3)
        axis.set_xlabel(factor_name)
        axis.set_ylabel("Mean eval success rate (normalized reward)")
        axis.set_title(PLOT_TITLES[factor_name])
        axis.set_ylim(0, 1.1)
        figure.tight_layout()
        figure.savefig(
            PLOT_DIR / f"success_rate_by_{factor_name}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)


def plot_twin_summary(summary: list[dict]) -> None:
    """Save the twin-pair importance chart."""

    # For each ["learning_rate", "batch_size", "buffer_size"] create the labels for the x-axis
    labels = []
    for row in summary:
        labels.append(row["factor_name"])

    # For each ["learning_rate", "batch_size", "buffer_size"] create the values for the y-axis
    values = []
    for row in summary:
        values.append(row["mean_difference"])

    # For each ["learning_rate", "batch_size", "buffer_size"] create the annotations 
    # for the bars with the mean_difference and the number of pairs
    annotations = []
    for row in summary:
        annotations.append(f"{row['mean_difference']:.3f}\nn={row['pair_count']}")

    # Calculate the upper limit for the y-axis based on the maximum value in values
    upper_limit = max(values) * 1.25
    if upper_limit <= 0:
        upper_limit = 1.0

    # Create the bar chart with the labels, values, and annotations
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(
        labels,
        values,
        color=IMPORTANCE_COLOR,
        edgecolor="white",
        linewidth=0.6,
    )
    axis.bar_label(bars, labels=annotations, padding=3)
    axis.set_xlabel("Changed factor")
    axis.set_ylabel("Mean absolute difference in success rate")
    axis.set_title(
        "Descriptive factor importance from twin configurations"
    )
    axis.set_ylim(0, upper_limit)
    figure.tight_layout()
    figure.savefig(
        PLOT_DIR / "twin_pair_importance.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    """Run the analysis and save every plot."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    average_success_rate = get_average_success_rate(runs, "eval_success_rate")
    print(f"Average success rate across all runs: {average_success_rate:.3f}")
    configuration_means = build_configuration_means(runs)
    average_success_rate = get_average_success_rate(configuration_means, "mean_success_rate")
    print(f"Average success rate across all configurations: {average_success_rate:.3f}")
    summaries: dict[str, pd.DataFrame] = {}
    for factor_name in FACTOR_NAMES:
        summaries[factor_name] = summarize_factor(
            configuration_means, factor_name
        )
    # ranges = compute_ranges(summaries)
    twin_differences = find_twin_pairs(configuration_means)
    twin_summary = summarize_twin_pairs(twin_differences)

    plot_factor_summaries(summaries)
    plot_twin_summary(twin_summary)


if __name__ == "__main__":
    main()
