#!/usr/bin/env python3
"""Render a title-free Avenir/Morandi scientific panel grid from long-form CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator


SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STYLE = SKILL_ROOT / "assets" / "publication_style.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return data


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows


def parse_layout(raw: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)[xX]([1-9][0-9]*)", raw.strip())
    if not match:
        raise ValueError(f"invalid layout {raw!r}; use ROWSxCOLS, for example 2x4")
    return int(match.group(1)), int(match.group(2))


def resolve_style(config: dict[str, Any], config_path: Path) -> tuple[Path, dict[str, Any]]:
    raw = config.get("style")
    if raw is None:
        path = DEFAULT_STYLE
    else:
        path = Path(raw)
        if not path.is_absolute():
            path = config_path.parent / path
    path = path.resolve()
    return path, load_json(path)


def validate_config(config: dict[str, Any]) -> None:
    panels = config.get("panels", [])
    if not panels:
        raise ValueError("configuration must contain at least one panel")
    panel_ids = [panel.get("id") for panel in panels]
    if None in panel_ids or len(set(panel_ids)) != len(panel_ids):
        raise ValueError("panel IDs must be present and unique")
    for panel in panels:
        for key in ("description", "methods", "x_label", "y_label"):
            if key not in panel:
                raise ValueError(f"panel {panel['id']!r} is missing {key!r}")
        if not str(panel["description"]).strip():
            raise ValueError(f"panel {panel['id']!r} has an empty description")
        if not panel["methods"]:
            raise ValueError(f"panel {panel['id']!r} has no methods")


def select_panels(config: dict[str, Any], raw_ids: str | None) -> list[dict[str, Any]]:
    panels = config["panels"]
    if raw_ids is None:
        return list(panels)
    requested = [value.strip() for value in raw_ids.split(",") if value.strip()]
    if not requested:
        raise ValueError("--panel-ids selected no panels")
    if len(set(requested)) != len(requested):
        raise ValueError(f"duplicate panel IDs requested: {requested}")
    by_id = {panel["id"]: panel for panel in panels}
    unknown = [value for value in requested if value not in by_id]
    if unknown:
        raise ValueError(f"unknown panel IDs: {unknown}; available: {list(by_id)}")
    return [by_id[value] for value in requested]


def configure_font(style: dict[str, Any], style_path: Path) -> tuple[Path, str]:
    font_spec = style.get("font", {})
    raw = font_spec.get("file", "fonts/Avenir Regular.ttf")
    font_path = Path(raw)
    if not font_path.is_absolute():
        font_path = style_path.parent / font_path
    font_path = font_path.resolve()
    if not font_path.is_file():
        raise FileNotFoundError(f"required bundled font is missing: {font_path}")
    font_manager.fontManager.addfont(str(font_path))
    family = font_manager.FontProperties(fname=str(font_path)).get_name()
    expected = font_spec.get("expected_family", "Avenir")
    if expected not in family:
        raise ValueError(f"font family mismatch: expected {expected!r}, got {family!r}")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": [family],
            "font.size": font_spec.get("size", 12),
            "axes.labelsize": font_spec.get("axes_label_size", 12),
            "xtick.labelsize": font_spec.get("tick_size", 12),
            "ytick.labelsize": font_spec.get("tick_size", 12),
            "legend.fontsize": font_spec.get("legend_size", 12),
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return font_path, family


def merged_columns(config: dict[str, Any], panel: dict[str, Any]) -> dict[str, str]:
    columns = {"method": "method", "x": "x", "y": "y", "std": "std"}
    columns.update(config.get("columns", {}))
    columns.update(panel.get("columns", {}))
    return columns


def numeric(value: str, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"non-numeric {context}: {value!r}") from exc
    if not np.isfinite(number):
        raise ValueError(f"non-finite {context}: {value!r}")
    return number


def extract_series(
    records: list[dict[str, str]],
    panel: dict[str, Any],
    method: str,
    columns: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = [columns[key] for key in ("method", "x", "y")]
    required.extend(panel.get("filters", {}).keys())
    missing = [column for column in required if column not in records[0]]
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(set(missing))}")
    filters = {str(key): str(value) for key, value in panel.get("filters", {}).items()}
    selected = [
        record
        for record in records
        if record[columns["method"]] == method
        and all(record[key] == value for key, value in filters.items())
    ]
    if not selected:
        raise ValueError(f"missing series for panel={panel['id']!r}, method={method!r}")
    points = []
    std_column = columns.get("std")
    for record in selected:
        x = numeric(record[columns["x"]], f"x for {panel['id']}/{method}")
        y = numeric(record[columns["y"]], f"y for {panel['id']}/{method}")
        if std_column and std_column in record and record[std_column] not in ("", None):
            std = numeric(record[std_column], f"std for {panel['id']}/{method}")
            if std < 0:
                raise ValueError(f"negative std for {panel['id']}/{method}: {std}")
        else:
            std = 0.0
        points.append((x, y, std))
    duplicate_x = [x for x, count in Counter(point[0] for point in points).items() if count > 1]
    if duplicate_x:
        raise ValueError(
            f"duplicate x values for {panel['id']}/{method}: {duplicate_x}; aggregate first"
        )
    points.sort(key=lambda point: point[0])
    return tuple(np.asarray(values, dtype=float) for values in zip(*points))


def method_order(panels: list[dict[str, Any]]) -> list[str]:
    output: list[str] = []
    for panel in panels:
        for method in panel["methods"]:
            if method not in output:
                output.append(method)
    return output


def linestyle(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 2 and isinstance(value[1], list):
        return value[0], tuple(value[1])
    return value


def build_method_styles(
    panels: list[dict[str, Any]], config: dict[str, Any], style: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    methods = method_order(panels)
    slots = style.get("style_slots", [])
    if len(methods) > len(slots):
        raise ValueError(
            f"{len(methods)} unique methods exceed {len(slots)} fixed Morandi style slots"
        )
    known = style.get("method_styles", {})
    used_slots: set[int] = set()
    assignments: dict[str, int] = {}
    for method in methods:
        if method in known:
            slot = int(known[method]["slot"])
            if slot < 0 or slot >= len(slots):
                raise ValueError(f"invalid style slot {slot} for {method}")
            assignments[method] = slot
            used_slots.add(slot)
    available = [index for index in range(len(slots)) if index not in used_slots]
    for method in methods:
        if method not in assignments:
            assignments[method] = available.pop(0)

    labels = config.get("labels", {})
    figure_style = style.get("figure", {})
    output: dict[str, dict[str, Any]] = {}
    for method in methods:
        draw = dict(slots[assignments[method]])
        draw["linestyle"] = linestyle(draw.get("linestyle", "-"))
        draw["linewidth"] = float(figure_style.get("line_width", 1.7))
        draw["markersize"] = float(figure_style.get("marker_size", 5.2))
        draw["label"] = labels.get(
            method,
            known.get(method, {}).get("label", method.replace("_", " ").title()),
        )
        output[method] = draw
    return output


def panel_code(index: int) -> str:
    value = index + 1
    letters = ""
    while value:
        value, remainder = divmod(value - 1, 26)
        letters = chr(ord("a") + remainder) + letters
    return letters


def apply_limits(axis: plt.Axes, panel: dict[str, Any]) -> None:
    if "xlim" in panel:
        axis.set_xlim(*panel["xlim"])
    if "ylim" in panel:
        axis.set_ylim(*panel["ylim"])


def draw_panel(
    axis: plt.Axes,
    records: list[dict[str, str]],
    panel: dict[str, Any],
    index: int,
    config: dict[str, Any],
    style: dict[str, Any],
    method_styles: dict[str, dict[str, Any]],
) -> tuple[list[Any], list[str]]:
    columns = merged_columns(config, panel)
    x_divisor = float(panel.get("x_scale", 1.0))
    if x_divisor == 0:
        raise ValueError(f"x_scale cannot be zero for panel {panel['id']!r}")
    shaded = set(panel.get("shade_std_for", []))
    handles: list[Any] = []
    labels: list[str] = []
    for method in panel["methods"]:
        x, y, std = extract_series(records, panel, method, columns)
        draw = dict(method_styles[method])
        label = draw.pop("label")
        line, = axis.plot(x / x_divisor, y, label=label, **draw)
        handles.append(line)
        labels.append(label)
        if method in shaded and np.any(std > 0):
            axis.fill_between(
                x / x_divisor,
                y - std,
                y + std,
                color=draw["color"],
                alpha=float(panel.get("std_alpha", 0.12)),
                linewidth=0,
            )

    axis.set_xlabel(panel["x_label"])
    axis.set_ylabel(panel["y_label"])
    axis.set_xscale(panel.get("x_scale_type", "linear"))
    axis.set_yscale(panel.get("y_scale_type", "linear"))
    apply_limits(axis, panel)
    figure_style = style.get("figure", {})
    minor_intervals = int(figure_style.get("minor_intervals", 10))
    if axis.get_xscale() == "linear":
        axis.xaxis.set_minor_locator(AutoMinorLocator(minor_intervals))
    else:
        axis.minorticks_on()
    if axis.get_yscale() == "linear":
        axis.yaxis.set_minor_locator(AutoMinorLocator(minor_intervals))
    else:
        axis.minorticks_on()
    axis.grid(
        True,
        which="major",
        linestyle="-",
        linewidth=float(figure_style.get("major_grid_linewidth", 0.55)),
        alpha=float(figure_style.get("major_grid_alpha", 0.35)),
    )
    axis.grid(
        True,
        which="minor",
        linestyle=":",
        linewidth=float(figure_style.get("minor_grid_linewidth", 0.35)),
        alpha=float(figure_style.get("minor_grid_alpha", 0.25)),
    )
    axis.set_axisbelow(True)
    axis.margins(x=float(panel.get("x_margin", 0.03)))
    caption_y = (
        figure_style.get("caption_y_with_xlabel", -0.30)
        if panel["x_label"]
        else figure_style.get("caption_y_without_xlabel", -0.20)
    )
    axis.text(
        0.5,
        caption_y,
        f"({panel_code(index)}) {panel['description']}",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=style.get("font", {}).get("caption_size", 12),
    )
    return handles, labels


def save_figure(figure: plt.Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    figure.savefig(paths[0], dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return paths


def plot_grid(
    records: list[dict[str, str]],
    config: dict[str, Any],
    style: dict[str, Any],
    panels: list[dict[str, Any]],
    layout: tuple[int, int],
    output_dir: Path,
    stem: str,
) -> list[Path]:
    row_count, column_count = layout
    if len(panels) != row_count * column_count:
        raise ValueError(
            f"layout {row_count}x{column_count} needs {row_count * column_count} panels, "
            f"got {len(panels)}"
        )
    figure_style = style.get("figure", {})
    default_figsize = (
        column_count * float(figure_style.get("panel_width", 4.5)),
        row_count * float(figure_style.get("panel_height", 3.9)) + 0.5,
    )
    figsize = tuple(config.get("figsize", default_figsize))
    figure, axes = plt.subplots(row_count, column_count, figsize=figsize, squeeze=False)
    styles = build_method_styles(panels, config, style)
    legend_by_method: dict[str, tuple[Any, str]] = {}
    for index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        handles, labels = draw_panel(axis, records, panel, index, config, style, styles)
        for method, handle, label in zip(panel["methods"], handles, labels):
            legend_by_method.setdefault(method, (handle, label))

    methods = method_order(panels)
    legend_handles = [legend_by_method[method][0] for method in methods]
    legend_labels = [legend_by_method[method][1] for method in methods]
    legend_ncol = int(config.get("legend_ncol", min(len(methods), 6)))
    legend_lines = (len(methods) + legend_ncol - 1) // legend_ncol
    # Reserve a physical bottom band for x-labels, panel captions, and the
    # global legend. A fixed normalized margin breaks on short one-row grids.
    caption_band_inches = 0.95 if any(panel["x_label"] for panel in panels) else 0.65
    legend_band_inches = 0.22 + 0.30 * legend_lines
    bottom = min(0.48, (caption_band_inches + legend_band_inches) / float(figsize[1]))
    figure.subplots_adjust(
        left=0.065,
        right=0.988,
        top=0.985,
        bottom=bottom,
        wspace=float(config.get("wspace", 0.28)),
        hspace=float(config.get("hspace", 0.72)),
    )
    figure.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=legend_ncol,
        frameon=False,
        fontsize=style.get("font", {}).get("legend_size", 12),
    )
    dpi = int(config.get("dpi", figure_style.get("dpi", 220)))
    return save_figure(figure, output_dir, stem, dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Long-form input CSV")
    parser.add_argument("--config", required=True, type=Path, help="Panel specification JSON")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stem", default="figure", help="Output filename stem")
    parser.add_argument("--layout", required=True, help="Required ROWSxCOLS layout")
    parser.add_argument(
        "--panel-ids",
        default=None,
        help="Comma-separated panel IDs in display order; default: all configured panels",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.csv.resolve()
    config_path = args.config.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_json(config_path)
    validate_config(config)
    layout = parse_layout(args.layout)
    panels = select_panels(config, args.panel_ids)
    if len(panels) != layout[0] * layout[1]:
        raise ValueError(
            f"--layout {args.layout} requires {layout[0] * layout[1]} panels, "
            f"but {len(panels)} were selected"
        )
    style_path, style = resolve_style(config, config_path)
    font_path, font_family = configure_font(style, style_path)
    records = load_rows(csv_path)
    outputs = plot_grid(records, config, style, panels, layout, output_dir, args.stem)
    metadata = {
        "input_csv": str(csv_path),
        "input_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "config": str(config_path),
        "style": str(style_path),
        "font": str(font_path),
        "font_family": font_family,
        "font_sha256": hashlib.sha256(font_path.read_bytes()).hexdigest(),
        "layout": f"{layout[0]}x{layout[1]}",
        "panels": [panel["id"] for panel in panels],
        "outputs": [str(path) for path in outputs],
    }
    metadata_path = output_dir / f"{args.stem}.metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"outputs": metadata["outputs"], "metadata": str(metadata_path)}))


if __name__ == "__main__":
    main()
