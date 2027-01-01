# Input and panel schema

Use one CSV row per plotted point. Map arbitrary source columns to logical fields.

```json
{
  "columns": {
    "method": "method",
    "x": "budget_macs",
    "y": "metric_mean",
    "std": "metric_std"
  },
  "legend_ncol": 5,
  "panels": [
    {
      "id": "task_a_macs",
      "description": "Task A — MAC budget",
      "filters": {"task": "task_a"},
      "methods": ["method_a", "method_b"],
      "x_scale": 1000000,
      "x_label": "MAC budget (M)",
      "y_label": "MSE",
      "shade_std_for": ["method_b"]
    }
  ]
}
```

Required panel fields:

- `id`: unique selection identifier.
- `description`: caption text; the script prepends `(a)`, `(b)`, and so on.
- `methods`: ordered method IDs.
- `x_label` and `y_label`: truthful axis labels and units.

Optional panel fields:

- `filters`: exact CSV field/value filters applied before method selection.
- `columns`: overrides for `method`, `x`, `y`, and `std`.
- `x_scale`: numeric divisor applied to x values; default `1`.
- `shade_std_for`: methods whose real dispersion should be shaded.
- `xlim`, `ylim`: two-number visible ranges.
- `x_scale_type`, `y_scale_type`: Matplotlib scale names such as `linear` or `log`.
- `x_margin`: fractional horizontal margin; default `0.03`.

Optional top-level fields include `legend_ncol`, `dpi`, `figsize`, and `labels` for legend-label overrides. The script ignores title-like fields and never renders titles.

Invocation examples:

```bash
# All eight configured panels
python scripts/plot_figure.py --csv curves.csv --config plot.json \
  --output-dir figures --layout 2x4

# Any selected subset and order
python scripts/plot_figure.py --csv curves.csv --config plot.json \
  --output-dir figures --layout 1x3 --panel-ids panel_c,panel_a,panel_f
```
