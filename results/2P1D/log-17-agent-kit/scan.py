import sys, re, json, pathlib, statistics
if len(sys.argv)<2: raise SystemExit("python scan.py LOG ...")
def scan(path):
    b=re.sub(r'\x1b\[[0-9;]*m','',path.read_text(encoding="utf-8",errors="replace"))
    ids=re.findall(r'Failed to transfer KV cache for request ([^.\s]+)',b)
    u=[list(map(float,x)) for x in re.findall(r'usage attention=([.\d]+) state=([.\d]+) denied_checks=\[(\d+), (\d+)\]',b)]
    v=[(float(t),int(r),int(w)) for t,r,w in re.findall(r'Avg generation throughput: ([.\d]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs',b)]
    c=re.search(r'-(\d+)\.log$',path.name)
    ts=[t for t,r,w in v if c and r+w==int(c[1])]
    maps=re.findall(r'C8_MAP [^\n]+',b)
    mismatch=[x for x in maps if (m:=re.search(r' D=(\d+) P_after=(\d+)',x)) and m[1]!=m[2]]
    return dict(transfer_errors=len(ids),unique_error_ids=len(set(ids)),transfer_timing_lines=b.count("KV cache transfer for request "),http200=b.count("200 OK"),pool_peak=[max(x[i] for x in u) for i in (0,1)] if u else None,denied_first_last=[u[0][2:],u[-1][2:]] if u else None,running_peak=max((r for _,r,w in v),default=None),waiting_peak=max((w for _,r,w in v),default=None),full_load_sample_median=statistics.median(ts) if ts else None,diagnostic_rows=len(maps),unequal_length_rows=len(mismatch),first_examples=mismatch[:4])
print(json.dumps({str(p):scan(pathlib.Path(p)) for p in sys.argv[1:]},indent=2))

