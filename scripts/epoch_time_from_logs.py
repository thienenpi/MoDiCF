"""Median wall-clock seconds per epoch (stage 2) from log timestamps, by variant/dataset/GPU."""
import glob, re, statistics as st, sys
from collections import defaultdict
from datetime import datetime

SOURCES = {
    "M1": "latex/logs/gmddc-{d}-k10-b0.3-seed*.out",
    "M2": "backup/run2/logs/deconf-group-{d}-l1.0-k10-seed*.out",
    "RAID-CF": "backup/runfull1/logs/raid-cf-raid-cf-{d}-l1.0-gk10-k10-b0.3-seed*.out",
}
TS = re.compile(r'\[ INFO : (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ \] - (Epoch (\d+): train|Test_@)')
GPU = re.compile(r'NVIDIA (A100|V100|H100|RTX \w+|A40|A6000|L40S?|[A-Z]\d+)')

rows = defaultdict(list)
for v, pat in SOURCES.items():
    for d in ("baby", "tiktok", "allrecipes"):
        for f in sorted(glob.glob(pat.format(d=d))):
            gpu, ep, test = None, {}, {}
            last_ep = None
            for line in open(f, errors="ignore"):
                if gpu is None:
                    m = re.search(r'Job \d+ on (\w+)', line)
                    if m:
                        gpu = {'gpu01': 'A100sxm', 'gpu02': 'A100pci', 'gpu03': 'A100pci', 'gpu04': 'V100'}.get(m.group(1), m.group(1))
                m = TS.search(line)
                if not m:
                    continue
                t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                if m.group(3):
                    last_ep = int(m.group(3)); ep[last_ep] = t
                elif last_ep is not None and last_ep not in test:
                    test[last_ep] = t
            diffs = [(ep[k + 1] - ep[k]).total_seconds() for k in ep if k + 1 in ep]
            evals = [(test[k] - ep[k]).total_seconds() for k in test if k in ep]
            if len(diffs) < 10:
                print("skip", f, len(diffs), file=sys.stderr); continue
            rows[(v, d, gpu)].append((st.median(diffs), st.median(evals) if evals else float('nan'), len(ep)))

print("%-8s %-10s %-8s %3s  %8s  %8s  %s" % ("variant", "dataset", "gpu", "n", "s/epoch", "eval+cmp", "range s/epoch"))
for (v, d, g), r in sorted(rows.items(), key=lambda x: (x[0][1], x[0][2] or "", x[0][0])):
    e = [x[0] for x in r]; c = [x[1] for x in r]
    print("%-8s %-10s %-8s %3d  %8.1f  %8.1f  %.1f-%.1f  epochs=%s" % (
        v, d, g, len(r), st.median(e), st.median(c), min(e), max(e), sorted(set(x[2] for x in r))))
