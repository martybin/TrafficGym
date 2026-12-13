"""Portable JSON/CSV/Markdown reports and optional headless Matplotlib charts."""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from trafficgym.evaluation.runner import EvaluationReport


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            result.update(_flatten(value, f"{name}."))
        elif isinstance(value, (tuple, list)):
            result[name] = json.dumps(value, allow_nan=False)
        else:
            result[name] = value
    return result


def markdown_report(report: EvaluationReport) -> str:
    lines = [
        "# TrafficGym matched policy evaluation",
        "",
        "All policies use the same initial scenes and scenario seeds. All outcomes",
        "enter rate denominators. Rule-based is a privileged IDM/yield comparator",
        "quantized at policy frequency, not a sensor-only or learned policy.",
        "Learned DQN/PPO entries use encoded local observations and "
        "deterministic evaluation actions.",
        "",
        "| Policy | Success (95% Wilson CI) | Contact | Off-road | Timeout | Return (SE) "
        "| Successful travel time, s (n) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for summary in report.summaries:
        success = summary.success
        returns = summary.episode_return
        travel = summary.successful_travel_time
        se = f"{returns.standard_error:.3f}" if returns.standard_error is not None else "n/a"
        travel_text = (
            f"{travel.mean:.3f} ({travel.count})" if travel.mean is not None else "n/a (0)"
        )
        lines.append(
            f"| {summary.policy} | {success.count}/{success.total} = {success.rate:.1%} "
            f"[{success.ci95_low:.1%}, {success.ci95_high:.1%}] | "
            f"{summary.collision.rate:.1%} | {summary.offroad.rate:.1%} | "
            f"{summary.timeout.rate:.1%} | "
            f"{returns.mean:.3f} ({se}) | {travel_text} |"
        )
    for name, estimate in report.paired_return_differences.items():
        lines.extend(
            [
                "",
                f"Paired {name} return: mean={estimate.mean}, "
                f"SE={estimate.standard_error}, n={estimate.count}.",
            ]
        )
    lines.extend(
        [
            "",
            "Contact includes conservative swept candidates. Endpoint overlaps are",
            "separately recorded; a lack of endpoint overlap does not disprove contact",
            "between ticks. Travel times condition on success and have survivor bias.",
            "",
            "| Policy | Wait, s | Speed, m/s | Absolute jerk, m/s³ | Unsafe time "
            "| Yield violations | Conservative contacts | Endpoint overlaps |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for summary in report.summaries:
        lines.append(
            f"| {summary.policy} | {summary.waiting_time.mean:.3f} | {summary.mean_speed:.3f} | "
            f"{summary.mean_absolute_jerk:.3f} | {summary.unsafe_time_fraction:.1%} | "
            f"{summary.yield_violation_episodes} | {summary.conservative_contacts} | "
            f"{summary.endpoint_overlaps} |"
        )
    if report.paired_rule_minus_random_return is not None:
        paired = report.paired_rule_minus_random_return
        lines.extend(
            [
                "",
                f"Paired rule-minus-random return: mean={paired.mean}, "
                f"SE={paired.standard_error}, n={paired.count}.",
            ]
        )
    lines.extend(
        [
            "",
            "Wilson intervals and return standard errors are descriptive uncertainty",
            "estimates for this small seed suite, not a safety guarantee or significance test.",
            "",
            "Reserved training seeds: " + json.dumps(report.reserved_training_seeds),
            "",
            "## Configuration and provenance",
            "",
            "```json",
            json.dumps(
                {
                    "config": asdict(report.config),
                    "metadata": report.metadata,
                    "scenarios": [asdict(item) for item in report.scenarios],
                },
                indent=2,
                allow_nan=False,
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _plot(report: EvaluationReport, path: Path) -> None:
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise RuntimeError(
            "PNG charts require trafficgym[eval]; use --no-plot for data only"
        ) from error
    figure = Figure(figsize=(10, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    success_axis = figure.add_subplot(121)
    return_axis = figure.add_subplot(122)
    labels = [
        {
            "random": "Random",
            "rule-based": "Rule-based\n(privileged)",
            "dqn": "DQN\n(local observation)",
            "ppo": "Custom PPO\n(local)",
            "sb3-ppo": "SB3 PPO\n(local)",
        }.get(item.policy, item.policy)
        for item in report.summaries
    ]
    indexes = list(range(len(labels)))
    rates = [item.success.rate for item in report.summaries]
    success_axis.bar(indexes, rates, color="#3976a8")
    success_axis.errorbar(
        indexes,
        rates,
        yerr=[
            [max(0.0, item.success.rate - item.success.ci95_low) for item in report.summaries],
            [max(0.0, item.success.ci95_high - item.success.rate) for item in report.summaries],
        ],
        fmt="none",
        color="black",
        capsize=5,
    )
    for index, item in enumerate(report.summaries):
        success_axis.text(
            index,
            item.success.ci95_high + 0.035,
            f"{item.success.count}/{item.success.total}",
            ha="center",
        )
    success_axis.set(
        ylim=(0, 1.15), ylabel="Success fraction", title="Success: 95% Wilson intervals"
    )
    success_axis.set_xticks(indexes, labels)
    returns = []
    errors = []
    for item in report.summaries:
        assert item.episode_return.mean is not None
        returns.append(item.episode_return.mean)
        if item.episode_return.standard_error is not None:
            errors.append(item.episode_return.standard_error)
    return_axis.bar(indexes, returns, color="#d68b39")
    title = "Mean return: SE undefined for n<2"
    if len(errors) == len(returns):
        title = "Mean return: ±1 standard error"
        return_axis.errorbar(
            indexes,
            returns,
            yerr=errors,
            fmt="none",
            color="black",
            capsize=5,
        )
    return_axis.axhline(0, color="#888888", linewidth=0.8)
    return_axis.set(ylabel="Undiscounted episode return", title=title)
    return_axis.set_xticks(indexes, labels)
    figure.suptitle("TrafficGym | matched initial scenes | all episode outcomes included")
    figure.savefig(path, dpi=160)
    figure.clear()


def write_report(report: EvaluationReport, output: Path, *, plot: bool = True) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if plot:
        _plot(report, output / "comparison.png")
    (output / "results.json").write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        rows = [_flatten(asdict(item)) for item in report.episodes]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.md").write_text(markdown_report(report), encoding="utf-8")
