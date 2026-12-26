#!/usr/bin/env python3
"""从一个或多个组件结果包生成C2/C3覆盖、统计和PDF/PNG；不连接设备。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import (HERE, aggregate, file_digest, load_inputs,
                  read_json, summarize, write_csv)
from tables import c2_markdown


def serialized(rows):
    return [{k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
             for k, v in r.items()} for r in rows]


def merge_style(base, override):
    if not isinstance(override, dict):
        raise ValueError('样式配置必须是JSON对象')
    result = dict(base)
    for key, value in override.items():
        result[key] = merge_style(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True, help="结果目录或精简结果包目录")
    p.add_argument("--output", type=Path, required=True, help="输出目录；默认覆盖本次生成的同名文件")
    p.add_argument("--style", type=Path, default=HERE/"style.json")
    p.add_argument("--data-only", action="store_true", help="仅生成CSV/覆盖，不需要Matplotlib")
    a = p.parse_args()
    output = a.output.resolve()
    try:
        matrix = read_json(HERE/"matrix.json")
        style = merge_style(read_json(HERE/"style.json"), read_json(a.style))
        rows, sources, cohorts = load_inputs(a.inputs)
        if not cohorts:
            raise ValueError("输入没有C2/C3的case清单")
        aggregates, coverage, diagnostics = aggregate(rows, matrix, cohorts)
        matplotlib_version = None
        if not a.data_only:
            try:
                import matplotlib  # noqa: F401
                matplotlib_version = matplotlib.__version__
            except ImportError as e:
                raise ValueError("请先安装 python -m pip install -r plot/requirements.txt；或使用--data-only") from e
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output/"normalized_rows.csv", serialized(rows))
        (output/"normalized").mkdir(exist_ok=True)
        for identity in sorted({r['source_identity'] for r in rows}):
            write_csv(output/"normalized"/(identity+".csv"), serialized(r for r in rows if r['source_identity'] == identity))
        write_csv(output/"aggregates.csv", aggregates)
        # 全轴网格，数值空白即断线；供外部绘图复用。
        points = {(r["cohort"], r["bs"], r["misses"]): r for r in aggregates}
        write_csv(output/"plot_points.csv", [{**r, **points.get((r['cohort'], r['bs'], r['misses']), {})} for r in coverage])
        write_csv(output/"coverage.csv", coverage)
        write_csv(output/"native_drift.csv", diagnostics)
        (output/"c2_tables.md").write_text(c2_markdown(aggregates, coverage, cohorts, matrix,
                                                    style.get('tables', {}).get('c2')), encoding='utf-8')
        summary = summarize(aggregates, coverage, rows, cohorts, matrix)
        (output/"summary.md").write_text(summary, encoding="utf-8")
        (output/"matrix.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=2)+"\n")
        (output/"style.json").write_text(json.dumps(style, ensure_ascii=False, indent=2)+"\n")
        figures = []
        if not a.data_only:
            from render import generate
            figures = generate(output, aggregates, coverage, cohorts, matrix, style)
        manifest = {"version": 1, "inputs": sources, "cohorts": cohorts, "matrix_sha256": file_digest(HERE/"matrix.json"),
                    "style_source": str(a.style.resolve()), "style_sha256": file_digest(a.style),
                    "implementation_sha256": {name: file_digest(HERE/name) for name in ("components.py", "data.py", "render.py", "tables.py")},
                    "data_sha256": {name: file_digest(output/name) for name in ("aggregates.csv", "coverage.csv", "native_drift.csv", "plot_points.csv")},
                    "figures": figures, "tables": ['c2_tables.md'], "data_only": a.data_only, "matplotlib_version": matplotlib_version}
        (output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(2, f"PLOT_ERROR: {e}\n")
    print(summary)
    print(f"PLOT_OK output={output} figures={len(figures)} cohorts={len(cohorts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
