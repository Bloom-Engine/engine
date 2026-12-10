"""Instructions per frame of several render-perf builds: instructions.py [-r ROUNDS] [-w WORKLOAD] <binary>...

Runs them in turn, every workload ROUNDS times, and prints the median over the rounds of each run's p10 frame,
its change against the first binary, and how far apart the rounds of one binary are (the noise)."""
import re,statistics,subprocess,sys,tempfile,os
a=sys.argv[1:]; rounds=5
if a[0]=='-r': rounds=int(a[1]); a=a[2:]
W=['static-ultra','visibility-layered-overdraw','material-draws']; got={}
if a[0]=='-w': W=[a[1]]; a=a[2:]
out=os.path.join(tempfile.mkdtemp(),'r.json')
for r in range(rounds):
    for w in W:
        for b in a:
            t=subprocess.run([b,'--workload',w,'--width','1280','--height','720','--warmup','120','--frames','300','--out',out],capture_output=True,text=True)
            m=re.search(r'draw p10=(\d+).*end_frame p10=(\d+)',t.stdout)
            if not m: sys.exit(f'{b}: {t.stdout}{t.stderr}')
            for k,v in zip(('draw','end_frame'),m.groups()): got.setdefault((w,k,b),[]).append(int(v))
for w in W:
    for k in ('draw','end_frame'):
        base=statistics.median(got[w,k,a[0]])
        for b in a:
            v=got[w,k,b]; m=statistics.median(v)
            print(f'{w:28} {k:10} {os.path.basename(b):10} {m:12.0f} {100*(m/base-1):+7.2f}%   spread {100*(max(v)-min(v))/m:.2f}%')
