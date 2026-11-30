"""Compute and plot success-rate summaries for PushBlock runs.

The script reads the master CSV, keeps reward-usable rows, converts numeric
columns, computes one mean per configuration, summarizes each factor, and
compares configurations that differ in exactly one factor.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = "group14/data/master/runs_master_v3.csv"
PLOT_DIR = "group14/plots"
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

Configuration = tuple[float, float, float]

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11}
)


def strip_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from every string cell in a DataFrame.

    Args:
        frame: DataFrame with string columns.

    Returns:
        A new DataFrame with stripped cell values.
    """
    cleaned = frame.copy()
    for column in cleaned.columns:
        cleaned[column] = cleaned[column].str.strip()
    return cleaned


def read_csv(path: str) -> list[dict]:
    """Read a CSV file into clean row dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        Rows as dictionaries with stripped headers and string values.
    """
    # Pandas reads the whole file as text so spaces can be removed first.
    frame = pd.read_csv(path, dtype=str)
    frame = frame.fillna("")

    clean_headers = []
    for header in frame.columns:
        clean_headers.append(header.strip())
    frame.columns = clean_headers

    frame = strip_text_columns(frame)
    return frame.to_dict("records")


def filter_rows(rows: list[dict]) -> list[dict]:
    """Keep only rows marked as usable for reward modelling.

    Args:
        rows: Parsed CSV rows.

    Returns:
        Rows whose ``use_for_reward`` field is ``True``.
    """
    usable = []
    for row in rows:
        if row[FILTER_COLUMN] == "True":
            usable.append(row)
    return usable


def convert_columns(rows: list[dict], column_names: list[str]) -> list[dict]:
    """Convert selected columns from text to numbers.

    Args:
        rows: Parsed and filtered CSV rows.
        column_names: Names of the columns to convert.

    Returns:
        New rows with numeric values in the selected columns.
    """
    converted = []
    for row in rows:
        new_row = dict(row)
        for column_name in column_names:
            new_row[column_name] = float(new_row[column_name])
        converted.append(new_row)
    return converted


def mean_of_values(values: list[float]) -> float:
    """Return the arithmetic mean of a non-empty list of numbers.

    Args:
        values: Numbers to average.

    Returns:
        The arithmetic mean.
    """
    return sum(values) / len(values)


def configuration_key(row: dict) -> Configuration:
    """Build the three-value key that identifies a configuration.

    Args:
        row: Row with numeric factor columns.

    Returns:
        The configuration as a tuple of three numbers.
    """
    return (row["learning_rate"], row["batch_size"], row["buffer_size"])


def build_configuration_means(rows: list[dict]) -> dict[Configuration, float]:
    """Compute one mean success rate per hyperparameter configuration.

    Args:
        rows: Rows with numeric factors and success rates.

    Returns:
        One mean success rate per configuration key.
    """
    grouped: dict[Configuration, list[float]] = {}
    for row in rows:
        key = configuration_key(row)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(row[TARGET_COLUMN])

    # One average per configuration avoids over-weighting repeated runs.
    means: dict[Configuration, float] = {}
    for key, rates in grouped.items():
        means[key] = mean_of_values(rates)
    return means


def summarize_factor(
    configuration_means: dict[Configuration, float], factor_name: str
) -> list[dict]:
    """Average configuration means for one factor.

    Args:
        configuration_means: One mean per configuration.
        factor_name: Hyperparameter to summarize.

    Returns:
        Rows with factor values, means, and configuration counts.
    """
    factor_index = FACTOR_NAMES.index(factor_name)
    grouped: dict[float, list[float]] = {}
    for configuration, mean_rate in configuration_means.items():
        value = configuration[factor_index]
        if value not in grouped:
            grouped[value] = []
        grouped[value].append(mean_rate)

    # These averages use configurations, not the original repeated runs.
    summary = []
    for value in sorted(grouped):
        rates = grouped[value]
        summary.append(
            {
                "factor_value": value,
                "mean_success_rate": mean_of_values(rates),
                "n_config": len(rates),
            }
        )
    return summary


def build_factor_summaries(
    configuration_means: dict[Configuration, float],
) -> dict[str, list[dict]]:
    """Summarize every hyperparameter.

    Args:
        configuration_means: One mean per configuration.

    Returns:
        Factor summaries keyed by factor name.
    """
    summaries: dict[str, list[dict]] = {}
    for factor_name in FACTOR_NAMES:
        summaries[factor_name] = summarize_factor(
            configuration_means, factor_name
        )
    return summaries


def compute_ranges(summaries: dict[str, list[dict]]) -> dict[str, float]:
    """Compute the mean-success-rate range for every factor.

    Args:
        summaries: Factor summaries keyed by factor name.

    Returns:
        Ranges keyed by factor name.
    """
    ranges: dict[str, float] = {}
    for factor_name, summary in summaries.items():
        means = [row["mean_success_rate"] for row in summary]
        ranges[factor_name] = max(means) - min(means)
    return ranges


def find_changed_factor(first: dict, second: dict) -> str | None:
    """Return the factor that changes between two configurations.

    Args:
        first: First configuration row.
        second: Second configuration row.

    Returns:
        The changed factor name, or ``None`` if the pair is not a twin.
    """
    # Twin configurations must differ in exactly one factor.
    changed = []
    for factor_name in FACTOR_NAMES:
        if first[factor_name] != second[factor_name]:
            changed.append(factor_name)
    if len(changed) == 1:
        return changed[0]
    return None


def find_twin_pairs(
    configuration_means: dict[Configuration, float],
) -> dict[str, list[float]]:
    """Collect success-rate differences from twin configurations.

    Args:
        configuration_means: One mean per configuration.

    Returns:
        Absolute differences keyed by the factor that changed.
    """
    configurations = []
    for key, mean_rate in configuration_means.items():
        configurations.append(
            {
                "learning_rate": key[0],
                "batch_size": key[1],
                "buffer_size": key[2],
                "mean_success_rate": mean_rate,
            }
        )

    twin_differences: dict[str, list[float]] = {
        factor_name: [] for factor_name in FACTOR_NAMES
    }
    for first_index, first in enumerate(configurations):
        # Start from the next row so each pair is compared only once.
        for second in configurations[first_index + 1 :]:
            changed_factor = find_changed_factor(first, second)
            if changed_factor is None:
                continue
            difference = abs(
                first["mean_success_rate"] - second["mean_success_rate"]
            )
            twin_differences[changed_factor].append(difference)
    return twin_differences


def summarize_twin_pairs(
    twin_differences: dict[str, list[float]]
) -> list[dict]:
    """Summarize twin-pair differences for every factor.

    Args:
        twin_differences: Absolute differences keyed by factor name.

    Returns:
        Rows ordered by mean difference, largest first.
    """
    rows = []
    for factor_name in FACTOR_NAMES:
        differences = twin_differences[factor_name]
        if differences:
            mean_difference = mean_of_values(differences)
        else:
            mean_difference = 0.0
        # The mean difference is the descriptive impact of that factor.
        rows.append(
            {
                "factor_name": factor_name,
                "mean_difference": mean_difference,
                "pair_count": len(differences),
            }
        )
    ordered = sorted(
        rows, key=lambda row: row["mean_difference"], reverse=True
    )
    return ordered


def format_number(value: float) -> str:
    """Format a number without a decimal part when possible.

    Args:
        value: Number to format.

    Returns:
        The number as text.
    """
    if value == int(value):
        return str(int(value))
    return str(value)


def format_summary_row(row: dict) -> str:
    """Format one factor summary row for the console.

    Args:
        row: One factor summary record.

    Returns:
        A readable console line.
    """
    value = format_number(row["factor_value"])
    mean = row["mean_success_rate"]
    count = row["n_config"]
    return f"  {value} -> mean {mean:.3f}, n_config {count}"


def print_factor_summaries(
    summaries: dict[str, list[dict]],
    row_count: int,
    configuration_count: int,
) -> None:
    """Print data counts and factor summaries.

    Args:
        summaries: Factor summaries keyed by factor name.
        row_count: Number of rows used from the CSV.
        configuration_count: Number of unique configurations.
    """
    print(f"Rows used: {row_count}")
    print(f"Configurations: {configuration_count}")
    print("")
    for factor_name in FACTOR_NAMES:
        print(factor_name)
        for row in summaries[factor_name]:
            print(format_summary_row(row))
        print("")


def print_ranges(ranges: dict[str, float]) -> None:
    """Print factor ranges from largest to smallest.

    Args:
        ranges: Ranges keyed by factor name.
    """
    print("RANGE")
    ordered_names = sorted(
        ranges, key=lambda name: ranges[name], reverse=True
    )
    for factor_name in ordered_names:
        print(f"  {factor_name}: {ranges[factor_name]:.3f}")


def format_twin_summary_row(row: dict) -> str:
    """Format one twin-pair summary row for the console.

    Args:
        row: One twin-pair summary record.

    Returns:
        A readable console line.
    """
    factor_name = row["factor_name"]
    mean = row["mean_difference"]
    count = row["pair_count"]
    return (
        f"  {factor_name}: mean difference {mean:.3f}, "
        f"pair count {count}"
    )


def print_twin_summary(summary: list[dict]) -> None:
    """Print the ordered twin-pair summary.

    Args:
        summary: Twin-pair summary to print.
    """
    print("TWIN PAIRS")
    for row in summary:
        print(format_twin_summary_row(row))
    print("")


def format_bar_label(mean: float, count: int) -> str:
    """Format a bar label with a mean and a sample count.

    Args:
        mean: Mean shown on the first label line.
        count: Sample count shown on the second label line.

    Returns:
        A two-line bar label.
    """
    return f"{mean:.3f}\nn={count}"


def add_bar_labels(axis, bars, labels: list[str]) -> None:
    """Place a text label above each bar.

    Args:
        axis: Matplotlib axis to draw on.
        bars: Bars returned by ``axis.bar``.
        labels: Text to draw above each bar.
    """
    for bar, label in zip(bars, labels):
        x_position = bar.get_x() + bar.get_width() / 2
        y_position = bar.get_height()
        axis.text(
            x_position,
            y_position,
            label,
            ha="center",
            va="bottom",
        )


def calculate_ylim(values: list[float]) -> tuple[float, float]:
    """Return y-axis limits with room for bar labels.

    Args:
        values: Bar heights to fit.

    Returns:
        Lower and upper y-axis limits.
    """
    upper_limit = max(values) * 1.25
    if upper_limit <= 0:
        upper_limit = 1.0
    return (0, upper_limit)


def save_bar_chart(
    labels: list[str],
    values: list[float],
    annotations: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    color: str,
    ylim: tuple[float, float],
) -> None:
    """Save a labelled bar chart to the plot directory.

    Args:
        labels: Category names on the x-axis.
        values: Bar heights.
        annotations: Text placed above each bar.
        title: Chart title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        filename: Name of the PNG file.
        color: Bar colour.
        ylim: Lower and upper y-axis limits.
    """
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(
        labels,
        values,
        color=color,
        edgecolor="white",
        linewidth=0.6,
    )
    add_bar_labels(axis, bars, annotations)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_ylim(ylim[0], ylim[1])
    figure.tight_layout()
    figure.savefig(
        os.path.join(PLOT_DIR, filename),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_factor_summaries(summaries: dict[str, list[dict]]) -> None:
    """Save one bar chart per factor.

    Args:
        summaries: Factor summaries keyed by factor name.
    """
    for factor_name in FACTOR_NAMES:
        summary = summaries[factor_name]
        labels = [format_number(row["factor_value"]) for row in summary]
        values = [row["mean_success_rate"] for row in summary]
        annotations = [
            format_bar_label(row["mean_success_rate"], row["n_config"])
            for row in summary
        ]
        # Text labels keep bars evenly spaced, not placed at numeric x.
        save_bar_chart(
            labels=labels,
            values=values,
            annotations=annotations,
            title=PLOT_TITLES[factor_name],
            xlabel=factor_name,
            ylabel="Mean eval success rate (normalized reward)",
            filename=f"success_rate_by_{factor_name}.png",
            color=MEAN_COLOR,
            ylim=(0, 1.1),
        )


def plot_twin_summary(summary: list[dict]) -> None:
    """Save the twin-pair importance chart.

    Args:
        summary: Twin-pair summary to plot.
    """
    labels = [row["factor_name"] for row in summary]
    values = [row["mean_difference"] for row in summary]
    annotations = [
        format_bar_label(row["mean_difference"], row["pair_count"])
        for row in summary
    ]
    save_bar_chart(
        labels=labels,
        values=values,
        annotations=annotations,
        title="Descriptive factor importance from twin configurations",
        xlabel="Changed factor",
        ylabel="Mean absolute difference in success rate",
        filename="twin_pair_importance.png",
        color=IMPORTANCE_COLOR,
        ylim=calculate_ylim(values),
    )


def main() -> None:
    """Run the full analysis and save every plot."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    rows = read_csv(CSV_PATH)
    usable_rows = filter_rows(rows)
    numeric_rows = convert_columns(usable_rows, NUMERIC_COLUMNS)
    configuration_means = build_configuration_means(numeric_rows)
    summaries = build_factor_summaries(configuration_means)
    ranges = compute_ranges(summaries)
    twin_differences = find_twin_pairs(configuration_means)
    twin_summary = summarize_twin_pairs(twin_differences)

    print_factor_summaries(
        summaries, len(usable_rows), len(configuration_means)
    )
    print_ranges(ranges)
    print_twin_summary(twin_summary)
    plot_factor_summaries(summaries)
    plot_twin_summary(twin_summary)


if __name__ == "__main__":
    main()
