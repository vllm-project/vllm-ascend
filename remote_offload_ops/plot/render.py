"""只负责展示；数值、覆盖与统计由data.py计算，所有可调样式读取JSON。"""
from __future__ import annotations

import math
from pathlib import Path


def generate(output, aggregates, coverage, cohorts, matrix, style):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
    from matplotlib.patches import Patch

    global_style = style["global"]
    plt.rcParams.update({"font.family": global_style["font_family"], "font.size": global_style["font_size"],
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    batches, misses = matrix["batches"], matrix["misses"]
    nan = float("nan")
    outputs = []

    def settings(name):
        return {**global_style, **style["figures"][name]}

    def finish(fig, target, name):
        cfg = settings(name)
        fig.tight_layout()
        for fmt in cfg["formats"]:
            if fmt not in ("pdf", "png"):
                raise ValueError("当前仅支持PDF/PNG")
            path = target.with_suffix("."+fmt)
            fig.savefig(path, dpi=cfg["dpi"], bbox_inches="tight")
            outputs.append(str(path.relative_to(output)))
        plt.close(fig)

    def facets(name, facet_values=None, x_values=None, facet_key="misses"):
        cfg = settings(name)
        facet_values = misses if facet_values is None else facet_values
        x_values = batches if x_values is None else x_values
        columns = cfg["facet_columns"]
        rows = math.ceil(len(facet_values)/columns)
        size = cfg.get("size", [cfg["facet_size"][0]*columns, cfg["facet_size"][1]*rows])
        fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
        fig.suptitle(cfg["title"])
        for i, ax in enumerate(axes.flat):
            if i >= len(facet_values):
                ax.set_visible(False)
                continue
            ax.set_title(cfg["facet_title"].format(**{facet_key: facet_values[i]}))
            ax.set_xlabel(cfg["xlabel"])
            ax.set_ylabel(cfg["ylabel"])
            # 等距类别轴，不用真实BS间距遮掩小BS点；缺失点仍占一个完整位置。
            ax.set_xticks(range(len(x_values)), x_values)
            ax.set_xlim(-.5, len(x_values)-.5)
            ax.grid(axis="y", alpha=cfg["grid_alpha"])
        return fig, list(axes.flat), cfg

    def series(ax, points, miss, field, name, cfg, error_field=None):
        spec = style["series"][name]
        values, errors = [], []
        for b in batches:
            point = points.get((b, miss), {})
            values.append(point.get(field, nan))
            e = point.get(error_field or field+"_std", "")
            errors.append(e if e != "" else nan)
        options = {"label": spec["label"], "color": spec["color"], "linestyle": spec.get("linestyle", "-"),
                   "linewidth": cfg["line_width"], "marker": spec.get("marker", cfg["marker"]),
                   "markersize": cfg["marker_size"]}
        # n=1的std为空，不把50个iteration冒充独立重复生成误差条。
        if cfg["error_bars"] and any(math.isfinite(e) for e in errors):
            ax.errorbar(range(len(batches)), values, yerr=errors, capsize=2, **options)
        else:
            ax.plot(range(len(batches)), values, **options)

    def selected(cfg, key, allowed):
        values = cfg.get(key, allowed)
        if not isinstance(values, list) or not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
            raise ValueError(f"{key}展示子集必须是主矩阵中的非空、不重复列表: {values}")
        return values

    def stage_bars(ax, points, coordinates, cfg):
        bottom = [0.0]*len(coordinates)
        for stage in ("prepare", "gather", "commit"):
            values = [points.get(key, {}).get(stage+"_batch_mean_us", nan) for key in coordinates]
            spec = style["series"][stage]
            ax.bar(range(len(coordinates)), values, bottom=bottom, color=spec["color"], label=spec["label"])
            bottom = [a+b for a, b in zip(bottom, values)]
        spec = style["series"]["total"]
        ax.plot(range(len(coordinates)), [points.get(key, {}).get("batch_total_mean_us", nan) for key in coordinates],
                color=spec["color"], marker=spec["marker"], linestyle="none", label=spec["label"])
        if not any(key in points for key in coordinates):
            ax.text(.5, .5, cfg['empty_label'], transform=ax.transAxes, ha='center', va='center')
            ax.set_yticks([])
        elif cfg["legend"]:
            ax.legend(fontsize="small")

    for cid, meta in sorted(cohorts.items()):
        directory = Path(output)/cid
        directory.mkdir(exist_ok=True)
        points = {(r["bs"], r["misses"]): r for r in aggregates if r["cohort"] == cid}
        cells = {(r["bs"], r["misses"]): r for r in coverage if r["cohort"] == cid}
        if meta["group"] == "C2":
            variants = (("c2_latency", [(v+"_mean_us", v) for v in ("scatter", "scatter_native", "resident", "resident_native")]),
                        ("c2_delta", [(v+"_minus_native_mean_us", v) for v in ("scatter", "resident")]),
                        ("c2_overhead", [(v+"_over_native_pct", v) for v in ("scatter", "resident")]))
            for name, lines in variants:
                fig, axes, cfg = facets(name)
                for m, ax in zip(misses, axes):
                    for field, s in lines:
                        series(ax, points, m, field, s, cfg)
                    if name != "c2_latency":
                        ax.axhline(0, color="#999999", linewidth=.7)
                    if not any((b, m) in points for b in batches):
                        ax.text(.5, .5, cfg['empty_label'], transform=ax.transAxes, ha='center', va='center')
                        ax.set_yticks([])
                    elif cfg["legend"]:
                        ax.legend(fontsize="small")
                finish(fig, directory/name, name)
            name = "c2_speedup"
            cfg = settings(name)
            fig, ax = plt.subplots(figsize=cfg["size"])
            values = [[points.get((b, m), {}).get("scatter_resident_speedup", nan) for b in batches] for m in misses]
            finite = [v for row in values for v in row if math.isfinite(v)]
            # 只有单侧或全相等时也能画，不以强制0下界放大收益。
            lo, hi = min(finite, default=.9), max(finite, default=1.1)
            center = cfg["center"]
            span = max(abs(lo-center), abs(hi-center), .01)
            norm = TwoSlopeNorm(vmin=center-span, vcenter=center, vmax=center+span)
            image = ax.imshow(values, aspect="auto", cmap=cfg["cmap"], norm=norm)
            for y, m in enumerate(misses):
                for x, b in enumerate(batches):
                    p = points.get((b, m))
                    if p:
                        text = format(p["scatter_resident_speedup"], cfg["annotation_format"])+f"\nn={p['n']}"
                        ax.text(x, y, text, ha="center", va="center", fontsize=8)
            ax.set(title=cfg["title"], xlabel=cfg["xlabel"], ylabel=cfg["ylabel"])
            ax.set_xticks(range(len(batches)), batches)
            ax.set_yticks(range(len(misses)), misses)
            fig.colorbar(image, ax=ax, label=cfg["colorbar_label"])
            finish(fig, directory/name, name)
        else:
            name = "c3_stages"
            cfg = settings(name)
            shown_misses = selected(cfg, "misses", misses)
            shown_batches = selected(cfg, "batches", batches)
            fig, axes, cfg = facets(name, shown_misses, shown_batches)
            for m, ax in zip(shown_misses, axes):
                stage_bars(ax, points, [(b, m) for b in shown_batches], cfg)
            finish(fig, directory/name, name)
            name = "c3_stages_by_bs"
            cfg = settings(name)
            shown_batches = selected(cfg, "batches", batches)
            shown_misses = selected(cfg, "misses", misses)
            fig, axes, cfg = facets(name, shown_batches, shown_misses, facet_key="bs")
            for b, ax in zip(shown_batches, axes):
                stage_bars(ax, points, [(b, m) for m in shown_misses], cfg)
            finish(fig, directory/name, name)
        name = "coverage"
        cfg = settings(name)
        states = list(style["coverage"])
        fig, ax = plt.subplots(figsize=cfg["size"])
        values = [[states.index(cells[b, m]["status"]) for b in batches] for m in misses]
        ax.imshow(values, aspect="auto", cmap=ListedColormap(list(style["coverage"].values())),
                  norm=Normalize(vmin=-.5, vmax=len(states)-.5))
        for y, m in enumerate(misses):
            for x, b in enumerate(batches):
                cell = cells[b, m]
                text = f"n={cell['independent_runs']}" if cell["status"] == "ok" else cell["status"]
                if cell["status"] == "ok" and not cell["repeat_complete"]:
                    text += "*"
                ax.text(x, y, text, ha="center", va="center", fontsize=8)
        ax.set(title=cfg["title"].format(group=meta["group"], cohort=cid), xlabel=cfg["xlabel"], ylabel=cfg["ylabel"])
        ax.set_xticks(range(len(batches)), batches)
        ax.set_yticks(range(len(misses)), misses)
        if cfg["legend"]:
            ax.legend(handles=[Patch(color=color, label=s) for s, color in style["coverage"].items()],
                      loc="upper center", bbox_to_anchor=(.5, -.14), ncol=4, fontsize="small")
        finish(fig, directory/name, name)
    return outputs
