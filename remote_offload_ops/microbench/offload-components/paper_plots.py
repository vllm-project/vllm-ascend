"""从同一结果CSV生成轻量SVG；不插值缺失点，不依赖设备或绘图库。"""
from collections import defaultdict
from html import escape
from pathlib import Path
import math
import statistics


def plot(path, title, points, x_label="BS", log_x=False):
    values=[(name,float(x),float(y)) for name,series in points.items() for x,y in series]
    if not values: return
    xs=sorted({x for _,x,_ in values})
    transform=(lambda x:math.log2(x)) if log_x else (lambda x:x)
    lo,hi=min(map(transform,xs)),max(map(transform,xs))
    low=min(0,min(y for _,_,y in values)); high=max(y for _,_,y in values)
    if low==high: high=low+1
    xscale=lambda x:85+610*(transform(x)-lo)/(hi-lo or 1)
    yscale=lambda y:350-285*(y-low)/(high-low)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="420" viewBox="0 0 940 420">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="sans-serif" font-size="12" fill="#222">',
         f'<text x="85" y="26" font-size="17">{escape(title)}</text>',
         '<path d="M85 60V350H705" stroke="#555" fill="none"/>',
         f'<text x="350" y="404">{escape(x_label)}</text>']
    # 等距密集扫描保留全部点，仅抽稀刻度，避免64个x标签互相覆盖。
    tick_stride=max(1,math.ceil(len(xs)/10))
    for x in sorted(set(xs[::tick_stride]+[xs[-1]])):
        svg.append(f'<text x="{xscale(x):.2f}" y="372" text-anchor="middle">{x:g}</text>')
    for i in range(6):
        y=low+(high-low)*i/5
        svg.append(f'<text x="77" y="{yscale(y)+4:.2f}" text-anchor="end">{y:.4g}</text>')
    colors=['#0072b2','#d55e00','#009e73','#cc79a7','#e69f00','#333333']
    for index,(name,series) in enumerate(sorted(points.items())):
        color=colors[index%len(colors)]
        series=sorted(series)
        coords=' '.join(f'{xscale(x):.2f},{yscale(y):.2f}' for x,y in series)
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2" fill="none"/>')
        for x,y in series: svg.append(f'<circle cx="{xscale(x):.2f}" cy="{yscale(y):.2f}" r="3" fill="{color}"/>')
        svg.append(f'<text x="730" y="{80+index*20}" fill="{color}">{escape(name)}</text>')
    svg.append('</g></svg>')
    Path(path).write_text('\n'.join(svg)+'\n')


def generate(output, rows, expected_repeats=1):
    directory=Path(output)/'figures'; directory.mkdir(exist_ok=True)
    grouped=defaultdict(list)
    for row in rows:
        if row.get('status')=='ok': grouped[(row['group'],row['case_id'])].append(row)
    charts=defaultdict(lambda:defaultdict(list))
    for (group,case),repeats in grouped.items():
        if len(repeats)!=expected_repeats: continue
        row=repeats[0]
        def add(chart,label,x,field):
            values=[float(r[field]) for r in repeats if r.get(field) not in (None,'')]
            if len(values)==len(repeats): charts[chart][label].append((float(x),statistics.fmean(values)))
        if group=='C1':
            if row.get('kind')=='lim_miss':
                add(f'comp01_lim_miss_b{row["bs"]}','LIM',row['misses'],'lim_mean_us')
                continue
            for op in ('li','lis','lim'):
                add(f'comp01_c{row["seqlen"]}',op,row['bs'],op+'_mean_us')
        elif group=='C2':
            if row.get('kind')=='sfa_fusion':
                suffix='_ready' if row.get('scatter_backend')=='ready' else ''
                if row.get('execution')=='aclgraph': suffix+='_aclgraph'
                for op,label in (('native','SFA'),('split','Split (Scatter → SFA)'),('fused','ScatterSFA')):
                    add(f'comp02_fusion_h{row["heads"]}_m{row["misses"]}{suffix}',label,row['bs'],op+'_mean_us')
            else:
                for op in ('scatter','resident','scatter_native','resident_native'):
                    add(f'comp02_h{row["heads"]}_m{row["misses"]}',op,row['bs'],op+'_mean_us')
        elif group=='C3':
            for stage in ('prepare_batch','gather_batch','commit_batch','batch_total'):
                add(f'comp03_m{row["misses"]}',stage,row['bs'],stage+'_mean_us')
        elif group=='C5':
            add('comp05_port_skew',row['strategy'],row['port_cv'],'last_ready_mean_us')
        elif group=='C6a' and str(row.get('payload_wr_count'))=='1' and row.get('post_mode')=='chain':
            add('comp06_write',row['pages']+'_'+row['source_update'],row['payload_bytes'],'completion_mean_us')
            add('comp06_write_grid',row['pages']+'_'+row['source_update'],float(row['payload_bytes'])/1048576,'completion_mean_us')
            add('comp06_write_GBps',row['pages']+'_'+row['source_update'],float(row['payload_bytes'])/1048576,'payload_GBps')
        elif group=='C6b' and row.get('layout')=='single':
            label=f'{row["initiator"]}{row.get("aiv_cores","")}_{row.get("source_memory","")}'
            add('comp06_read',label,row['read_bytes'],'completion_mean_us')
        elif group=='C6b' and row.get('layout')=='split':
            label=f'{row["initiator"]}{row.get("aiv_cores","")}_{row.get("source_memory","")}'
            add('comp06_read_equal',label+'_w'+str(row['requested_window']),row['read_wr_count'],'completion_mean_us')
            add('comp06_read_equal_GBps',label+'_w'+str(row['requested_window']),row['read_wr_count'],'payload_GBps')
        elif group=='C6b' and row.get('layout') in ('contiguous','random'):
            label=f'{row["initiator"]}{row.get("aiv_cores","")}_{row.get("source_memory","")}_{row["layout"]}'
            add('comp06_read_window_n'+str(row['read_wr_count']),label,row['requested_window'],'completion_mean_us')
        elif group=='C7':
            m=row['union_misses_per_request']
            add(f'comp07_chunk_b{row["bs"]}_m{m}',row['mode'],row['pipeline_mib'],'total_mean_us')
            add(f'comp07_miss_b{row["bs"]}_k{row["pipeline_mib"]}',row['mode'],m,'total_mean_us')
            add(f'comp07_batch_m{m}_k{row["pipeline_mib"]}',row['mode'],row['bs'],'total_mean_us')
        elif group=='C8' and row.get('workload')=='notify_only_v2':
            # 纯通知固定8B，以按execution分组的表格呈现，不绘制伪payload扩展曲线。
            continue
        elif group=='C8' and str(row.get('delay_us'))=='0':
            add('comp08_handoff',row['method'],row['payload_bytes'],'handoff_mean_us')
        elif group=='C8':
            add('comp08_delay',row['method'],row['delay_us'],'handoff_mean_us')
    for name,points in charts.items():
        log_x=name in ('comp06_write','comp06_read','comp08_handoff')
        label='payload bytes (log2)' if log_x else 'port input CV' if name=='comp05_port_skew' else \
            'READ WR count (equal bytes)' if name.startswith('comp06_read_equal') else \
            'requested in-flight READs' if name.startswith('comp06_read_window') else \
            'injected CPU delay μs' if name=='comp08_delay' else \
            'payload MiB' if name in ('comp06_write_grid','comp06_write_GBps') else \
            'union misses/request' if 'lim_miss' in name or name.startswith('comp07_miss') else \
            'pipeline MiB' if name.startswith('comp07_chunk') else 'BS'
        unit='GB/s' if 'GBps' in name else 'μs/call or batch'
        plot(directory/(name+'.svg'),name+' — '+unit,points,label,log_x)
