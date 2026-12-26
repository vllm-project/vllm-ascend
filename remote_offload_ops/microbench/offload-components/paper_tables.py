"""组件实验的离线Markdown表格；只呈现已采集数据，不修改设备计时。"""
from collections import defaultdict
import math
import statistics


C8_METHODS = ("device_only", "event", "host_func", "memory", "urma")
C8_FIELDS = ("handoff_mean_us", "cpu_handler_mean_us", "baseline_mean_us",
             "delta_mean_us", "delta_pct")


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _mean_cell(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) not in (None, "")]
    if len(values) != len(rows) or not values or not all(map(math.isfinite, values)):
        return "—"
    return f"{statistics.fmean(values):.3f}"


def _methods(memory, delay):
    if memory in ('urma_hbm','urma_ubc_hbm','urma_ubg_hbm'):
        return ('device_only','urma')
    return C8_METHODS[:-1] if delay==0 else C8_METHODS[1:-1]


def c2_fusion_markdown(rows,expected_repeats):
    selected=[r for r in rows if r.get('kind')=='sfa_fusion']
    if not selected: return ''
    graph_scatter=any(r.get('split_scatter_graph') for r in selected)
    lines=['## C2：相同ready输入的Scatter/SFA融合对照','',
        '时间单位μs；eager用设备Event计完整调用/同流链，aclgraph计整张图的replay（不计capture）。原生SFA参考使用同行执行模式。',
        '全部关闭mirror更新，MTP3、H32。Tail为最后一路有效causal tail，槽位容量固定256。',
        'Union miss/请求是四query去重后的M，不乘4；batch安装token数=BS×M，payload=BS×M×656B，不跨请求合并。',
        'Split为真实Scatter→原生SFA链，不是两个独立均值相加。miss-plan由Scatter设备核解析回包并输出slots；回包预置、H2D与校验不计时。',
        'Split Scatter取同一Split链内Scatter的msprof设备Task Duration，不使用独立Scatter，也不通过减去原生SFA估算。',
        '净掩盖率 = (Split Event − ScatterSFA Event) / Split Scatter；是整条链的净节省，不是物理搬运重叠率。无合法设备任务时留空。',
        '图内N次且校验关闭的行仅供诊断；时间是整图Event除以N，不与单次已校验结果混算。',
        'Scatter后端：ready含设备generation检查（prepacked / plan入口）；reference为不检查ready的旧诊断，不能混算。',
        '各子运行使用相同seed/逻辑KV/slot分配；保留各自Native参考，漂移不归因于融合。']
    if graph_scatter:
        lines.append('Scatter独立图使用Split的Scatter（miss-plan仍生成slots），去掉SFA后用Event单独实测；'
                     '独立图归一化%=(Split Event−ScatterSFA Event)/Scatter独立图 Event，不与链内净掩盖率混算。')
    headers=['执行模式','Scatter后端','输入准备','分拆输入','图内调用/校验','BS','Union miss/请求','Tail',
             'SFA','Split（Scatter→SFA）','ScatterSFA','Split Scatter','净掩盖率%','节省μs','节省%','Native漂移μs']
    if graph_scatter: headers += ['Scatter独立图','独立图归一化%']
    headers += ['n/状态']
    lines += ['', '| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
    grouped=defaultdict(list)
    for r in selected:
        grouped[(int(r['bs']),int(r['misses']),int(r.get('tail_tokens',256)),r.get('execution','eager'),
                 r.get('scatter_backend','reference'),r.get('input_prep','rebuild'),r.get('split_input','prepacked'),
                 int(r.get('graph_launches',1)),not r.get('skip_verify',False))].append(r)
    fields=('native_mean_us','split_mean_us','fused_mean_us','split_scatter_mean_us','fusion_scatter_covered_pct',
            'fusion_saved_mean_us','fusion_saved_pct','native_drift_mean_us')
    if graph_scatter: fields += ('scatter_graph_mean_us','fusion_scatter_graph_normalized_pct')
    for (b,m,tail,execution,scatter_backend,input_prep,split_input,launches,verified),group in sorted(grouped.items()):
        valid=[r for r in group if r.get('status')=='ok']
        complete=len(valid)==expected_repeats and len({r['repeat_id'] for r in valid})==expected_repeats
        cells=[_mean_cell(valid,f) for f in fields]
        lines.append('| '+' | '.join([execution,scatter_backend,input_prep,split_input,f'{launches}/'+('开' if verified else '关'),
                                      str(b),str(m),str(tail),*cells,
                                      f'{len(valid)}/{expected_repeats} '+('ok' if complete else 'partial')])+' |')
    return '\n'.join(lines)+'\n'


def c8_markdown(rows, expected_repeats):
    selected = [r for r in rows if r.get("group") == "C8"]
    if not selected:
        return ""
    lines = [
        "## C8：最小CPU–NPU通知往返时延", "",
        "各列为独立进程均值的等权平均，时间单位为μs；跨repeat标准差见"
        "`repeat_summary.csv`。缺项不补零，partial仅展示已有数据，不视为完整结果。", "",
        "`notify_only_v2`只交换8B generation/ack，不遍历payload、不执行XOR/DU或人工忙等；"
        "`legacy_xor_v1`是历史带计算的工作负载，只作历史诊断，禁止混合汇总。", "",
        "`handoff`与`cpu_handler`使用不同计时钟，不能相加；主结果是通知往返总时间，"
        "不是单向物理链路时延。delta是相对设备参考的增量，不是纯物理同步成本。", "",
    ]
    groups = defaultdict(lambda: defaultdict(list))
    diagnostics = []
    for row in selected:
        if row.get("status") != "ok":
            diagnostics.append(row)
        if row.get("method") not in C8_METHODS or row.get("payload_bytes") in (None, ""):
            continue
        groups[(row.get("workload", "legacy_xor_v1"), row.get("execution", "eager"),
                row.get("memory_path", "mapped_host"), int(row["payload_bytes"]),
                int(row.get("delay_us", 0)))][row["method"]].append(row)
    for (workload, execution, memory, payload, delay), methods in sorted(groups.items()):
        lines += [
            f"### {_cell(workload)} / {_cell(execution)} / {_cell(memory)} / {payload} B / delay={delay} μs", "",
            "baseline取同一workload、execution、memory_path和payload、delay=0的device_only；"
            "缺失则留空，不借用另一执行模式的baseline。", "",
            "| 方法 | 图范围 | handoff_mean_us ↓ | cpu_handler_mean_us | baseline_mean_us | "
            "delta_mean_us | delta_pct (%) | repeats | 状态 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
        # 历史非零delay仅执行三条CPU路径；v2只测零delay。
        for method in _methods(memory,delay):
            records = methods.get(method, [])
            repeats = [r for r in records if r.get("status") == "ok"]
            count = len(repeats)
            status = "ok" if count == expected_repeats else "partial" if count else (
                "unsupported" if records and all(r.get("status") == "unsupported" for r in records) else "missing")
            scope = ", ".join(sorted({r.get("graph_scope", "none") for r in records})) or "—"
            cells = [_mean_cell(repeats, field) for field in C8_FIELDS]
            if method == "device_only":
                cells[1] = "—"
            lines.append("| " + " | ".join([method, _cell(scope), *cells,
                                             f"{count}/{expected_repeats}", status]) + " |")
        lines.append("")
    paired_groups = defaultdict(lambda: defaultdict(list))
    for key, methods in groups.items():
        workload, execution, memory, payload, delay = key
        paired_groups[(workload, memory, payload, delay)][execution] = methods
    for (workload, memory, payload, delay), executions in sorted(paired_groups.items()):
        if "graph" not in executions:
            continue
        lines += [f"### 图与非图对照：{_cell(workload)} / {_cell(memory)} / {payload} B / delay={delay} μs", "",
                  "只汇总两种模式都成功的同repeat配对；差值/百分比先在repeat内计算，再等权汇总。", "",
                  "| 方法 | 图范围 | eager μs | graph μs | graph−eager μs | 变化 % | 配对repeat |",
                  "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |"]
        for method in _methods(memory,delay):
            direct = {str(r["repeat_id"]): r for r in executions.get("eager", {}).get(method, []) if r.get("status") == "ok"}
            replay = {str(r["repeat_id"]): r for r in executions["graph"].get(method, []) if r.get("status") == "ok"}
            common = sorted(direct.keys() & replay.keys())
            erows, grows = [direct[k] for k in common], [replay[k] for k in common]
            scope = ", ".join(sorted({r.get("graph_scope", "—") for r in executions["graph"].get(method, [])})) or "—"
            cells = [_mean_cell(erows, "handoff_mean_us"), _mean_cell(grows, "handoff_mean_us"),
                     _mean_cell(grows, "graph_minus_eager_mean_us"), _mean_cell(grows, "graph_minus_eager_pct")]
            lines.append("| " + " | ".join([method, _cell(scope), *cells, f"{len(common)}/{expected_repeats}"]) + " |")
        lines.append("")
    if diagnostics:
        lines += ["### 未通过或未支持的记录", "",
                  "| case | execution | repeat | 状态 | 原因 |",
                  "| :--- | :--- | ---: | :--- | :--- |"]
        for row in diagnostics:
            lines.append("| " + " | ".join(_cell(row.get(field, "—")) for field in
                         ("case_id", "execution", "repeat_id", "status", "reason")) + " |")
        lines.append("")
    lines += [
        "### 通知方式", "",
        "| 方法 | 执行路径 |",
        "| :--- | :--- |",
        "| device_only | NPU发布request并直接写相同generation的ack，后继核确认ack；没有CPU处理。 |",
        "| event | producer结束后记录Event；Host阻塞等待并原样应答ack，再下发consumer。graph使用两个图片段，Event/CPU在图外，标记split_host_event。 |",
        "| host_func | stream中排producer、原生HostFunc和consumer；CPU回调只检查代次并原样应答ack。graph尝试完整捕获，不支持则显式记录。 |",
        "| memory | CPU线程轮询request并原样写ack，consumer轮询ack；graph捕获producer和consumer，CPU线程常驻图外。 |",
        "| urma（可选） | AIV将8B generation从注册HBM WRITE到Host MR；CPU线程轮询并WRITE 8B ack到HBM，consumer确认；graph为完整单图。 |", "",
        "原四条路径使用同一份mapped Host分配；其device_only不是纯HBM基线，也不是零工作。"
        "v2只保留代次核对、发布/观察和必要缓存维护；逻辑消息各8B不代表实际总线只传16B，"
        "cache-line维护与控制打点也产生流量。默认不建URMA链，所有方式均不经过Pool业务服务。", "",
        "`urma_hbm`单独列URMA与本路径的device_only参考：后者直接在相同HBM写ack，"
        "控制/ticks仍用mapped Host。不拿mapped_host参考给URMA算delta。每轮只有一条请求WRITE和"
        "一条应答WRITE；两侧成功CQE排空后才复用，CQE收尾不额外串在ack观察前。", "",
        "`urma_ubc_hbm`与`urma_ubg_hbm`使用相同双进程驱动、8B request/ACK、CPU处理段和"
        "NPU测试核；仅配置RM+CTP（UBC）或RM+RTP（UBG）及对应EID。handler记录在窗口结束后"
        "批量回传，窗口内不增加TCP或额外WRITE。各自配同内存路径/执行模式的HBM参考。", "",
        "### 字段与计时边界", "",
        "| 字段 | 定义 |",
        "| :--- | :--- |",
        "| handoff_mean_us | v2为producer确认gate后、发布request之前的begin，到consumer观察相同generation的ack后的end；"
        "按校准GetSystemCycle频率换算。包含通知、必要缓存维护、调度及应答，不含业务计算。 |",
        "| cpu_handler_mean_us | v2为CPU进入Handle到核对request、原样写回并刷新ack后的墙钟时间。"
        "不含handler调用前的Event等待、回调调度或外层轮询；device_only不执行handler，以—表示。 |",
        "| URMA的cpu_handler_mean_us | 从CPU观察请求后进入应答段，到核对代次、填充并发布8B ACK源、"
        "调用URMA post返回；不含外层请求轮询和post后的CQE drain，不是NPU观察ack的时刻。 |",
        "| baseline_mean_us | 同repeat、相同workload/execution/memory_path/payload且delay=0的device_only handoff均值。 |",
        "| delta_mean_us | 每个repeat先算handoff_mean_us − baseline_mean_us，再等权汇总。 |",
        "| delta_pct | 每个repeat先算100 × delta_mean_us / baseline_mean_us，再等权汇总；"
        "多repeat时不等于用表中两个均值重新计算百分比。 |",
        "| graph_minus_eager_mean_us / pct | 同repeat、同workload/消息/方法的graph相对eager的差值和百分比；不支持或无配对时留空。 |",
        "| delay_us | v2固定0；历史XOR版本才有人工handler目标时长，不用于新通信主表。 |", "",
        "分配/注册、参数H2D和producer等待初始gate的时间不在handoff区间内；"
        "consumer记录end之后的Host收尾同步、读回及落盘也不在内。ack发布后两端收尾可重叠，"
        "不能把handler和剩余时间当成严格串行的分段计时。event路径中"
        "等待producer完成、执行handler并重新下发consumer的间隙则在区间内。", "",
        "图捕获/销毁、参数H2D和preflight均不计入样本；v2固定8B，smoke只缩短warmup/iterations。"
        "负delta不截零，也不解释为负通信成本；应先核对配对、样本波动和设备参考路径。"
        "历史legacy结果包含payload生成/验证和XOR工作，不能按v2解释。", "",
    ]
    return "\n".join(lines)
