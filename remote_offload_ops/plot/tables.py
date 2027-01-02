"""Markdown展示层；只消费已聚合数值，不更改采样资格、覆盖或统计口径。"""
from __future__ import annotations


def c2_markdown(aggregates, coverage, cohorts, matrix, options=None):
    options = options or {}
    precision, pct_precision = options.get("precision", 3), options.get("pct_precision", 2)
    for value in (precision, pct_precision):
        if not isinstance(value, int) or not 0 <= value <= 9:
            raise ValueError("表格精度须为0..9整数")
    points = {(r['cohort'], r['bs'], r['misses']): r for r in aggregates if r['group'] == 'C2'}
    cells = {(r['cohort'], r['bs'], r['misses']): r for r in coverage if r['group'] == 'C2'}
    lines = ["# C2：SFA时延与附加开销", "",
             "时延单位为μs/call，越低越好。数值先按每次运行的50轮均值计算，再对独立运行等权聚合。",
             "n>1时绝对时延显示均值±运行均值的样本标准差；n=1不估计重复波动。缺失/失败保持“—”，不补零。",
             "Native-S是Scatter子运行的原生参考，Native-R是Resident子运行的原生参考，两者不合并。",
             "附加开销相对各自Native计算；Scatter/Resident>1表示Resident更快，它是跨子运行比值，不是纯Scatter指令成本。",
             "Native漂移为Native-R−Native-S，不校正、不据此删慢轮；所有状态与完整来源见coverage.csv、normalized_rows.csv和manifest.json。", ""]

    def value(point, field, percent=False, spread=False):
        if not point or point.get(field, '') == '':
            return '—'
        digits = pct_precision if percent else precision
        text = f"{point[field]:.{digits}f}"
        if spread and point.get(field+'_std', '') != '':
            text += f" ± {point[field+'_std']:.{digits}f}"
        return text

    selected = [(cid, meta) for cid, meta in sorted(cohorts.items()) if meta['group'] == 'C2']
    if not selected:
        lines += ["输入中没有C2数据。", ""]
    for cid, meta in selected:
        measured = sum(key[0] == cid for key in points)
        total = len(matrix['batches'])*len(matrix['misses'])
        lines += [f"## {cid}", "", f"主矩阵覆盖：{measured}/{total}；不同cohort分别列出，不混合。", ""]
        for m in matrix['misses']:
            lines += [f"### 每请求union miss={m}", "", "绝对时延（μs/call ↓）：", "",
                      "| BS | ScatterSFA | Native-S | Resident | Native-R | 独立n/计划 | 状态 |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
            for b in matrix['batches']:
                point, cell = points.get((cid, b, m)), cells[cid, b, m]
                fields = ('scatter_mean_us', 'scatter_native_mean_us', 'resident_mean_us', 'resident_native_mean_us')
                values = [value(point, f, spread=True) for f in fields]
                state = cell['status']+(' (partial)' if point and point['repeat_status'] == 'partial' else '')
                lines.append('| '+' | '.join([str(b), *values, f"{cell['independent_runs']}/{cell['requested_runs']}", state])+' |')
            lines += ["", "附加开销、跨子运行加速比与Native漂移：", "",
                      "| BS | Scatter−Native-S μs | 开销 % | Resident−Native-R μs | 开销 % | Scatter−Resident μs | Scatter/Resident × | Native漂移 μs | 漂移 % |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for b in matrix['batches']:
                point = points.get((cid, b, m))
                fields = ('scatter_minus_native_mean_us', 'scatter_over_native_pct',
                          'resident_minus_native_mean_us', 'resident_over_native_pct',
                          'scatter_minus_resident_mean_us', 'scatter_resident_speedup', 'native_drift_us', 'native_drift_pct')
                lines.append('| '+' | '.join([str(b), *[value(point, f, percent=f.endswith('_pct')) for f in fields]])+' |')
            lines.append('')
    return '\n'.join(lines)
