import json, sys
from collections import defaultdict, Counter
order = ['none','one edge','two adjacent','two disjoint','triangle','star','path','4-cycle','triangle + pendant','all but one','all six']
ne = {'none':0,'one edge':1,'two adjacent':2,'two disjoint':2,'triangle':3,'star':3,'path':3,'4-cycle':4,'triangle + pendant':4,'all but one':5,'all six':6}
res = [r for fn in sys.argv[1:] for r in json.load(open(fn))]
inst = Counter(r['graph'] for r in res); types = defaultdict(set)
for r in res:
    for t in r['types']: types[r['graph']].add(t)
key = lambda s: (0, int(s)) if s.isdigit() else (1, s)
print(f"{len(res)} instances")
for g in order:
    print(f"{g:20s} {ne[g]}  {inst[g]:4d}  {', '.join(sorted(types[g], key=key))}")
