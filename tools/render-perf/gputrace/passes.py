# GPU time of each pass of render-perf builds: passes.py [-e] <workload> <rounds> <binary[@VAR=value]>...
# Needs gputrace.dylib beside it: clang -O2 -fobjc-arc -dynamiclib -framework Metal -framework Foundation gputrace.m -o gputrace.dylib
# Runs take turns. A round's time of a pass is the 5th percentile of its frames. The GPU's clock follows the machine's load,
# so each binary is judged by its fastest rounds (the lowest sum), and the first binary runs twice a round ("again"): the noise.
import subprocess,os,sys
import tempfile
D=os.path.dirname(os.path.abspath(__file__)); H=tempfile.mkdtemp(); A=sys.argv[1:]; each=A[0]=='-e'; A=A[each:]
w,rounds,bins=A[0],int(A[1]),A[2:]; runs=[('again' if i==len(bins) else os.path.basename(b),b) for i,b in enumerate(bins+[bins[0]])]; got={n:[] for n,_ in runs}
def low(v): v=sorted(v); return v[len(v)//20]
def one(b):
    b,*extra=b.split('@')
    env=dict(os.environ,GPUTRACE=H+'/t.txt',GPUTRACE_PASSES=H+'/p.txt',GPUTRACE_FRAME='1',GPUTRACE_FILL=os.environ.get('FILL','3000'),DYLD_INSERT_LIBRARIES=D+'/gputrace.dylib',**dict(x.split('=') for x in extra))
    subprocess.run([b,'--workload',w,'--width','1280','--height','720','--warmup','60','--frames','200','--out',H+'/o.json'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
    L=[l.split('\t') for l in open(H+'/p.txt').read().splitlines()]; P={}
    L=[l for l in L if l[0]!='fill']
    spans=[[]]
    for n,k,*t in L[len(L)//4:]:
        t=list(map(int,t))
        if all(0<x<2**63 for x in (t[:2] if k=='c' else t)): P.setdefault(n,[]).append(((t[1]-t[0])/1e3,(t[3]-t[2])/1e3)); spans[-1]+=[(t[0],t[1]),(t[2],t[3])] if k!='c' else [(t[0],t[1])]
        if n=='bloom_composite_pass': spans.append([])
    # The time some pass ran, each frame: passes overlap, and then each one's own time is longer. The composite is a frame's last.
    busy=[]
    for frame in spans[1:-1]:
        now=end=0
        for a,b in sorted(frame):
            if b>end: now+=b-max(a,end); end=b
        busy.append(now/1e3)
    frames=len(P['taa_pass']); P={n:(low([x[0] for x in v]),low([x[1] for x in v]),len(v)/frames) for n,v in P.items()}
    return low(busy),sum((v+f)*per for v,f,per in P.values()),P
for r in range(rounds):
    k=r%len(runs)
    for n,b in runs[k:]+runs[:k]: got[n].append(one(b))
print(f'{w}, {rounds} rounds: GPU time per frame, us'); base=None
for n,_ in runs:
    s=sorted(x[0] for x in got[n]); m=(s[0],s[1],sum(s[:3])/len(s[:3])); base=base or m
    print(f'  {n:34} best {m[0]:6.0f} ({100*(m[0]/base[0]-1):+.1f}%) second {m[1]:6.0f} ({100*(m[1]/base[1]-1):+.1f}%) mean of best three {m[2]:6.0f} ({100*(m[2]/base[2]-1):+.1f}%) slowest {s[-1]:6.0f}')
if each:
    # per pass, the mean of the three fastest rounds
    T={n:[P for *_,P in sorted(got[n],key=lambda x:x[0])[:3]] for n,_ in runs}; names=[n for n,_ in runs]
    at=lambda n,p: sum(sum(P[p][:2]) for P in T[n] if p in P)/len(T[n])
    print(f'{"pass (vertex + fragment, us)":28}'+''.join(f'{n[-16:]:>18}' for n in names))
    part=lambda n,p,i: sum(P[p][i] for P in T[n] if p in P)/len(T[n])
    for p in sorted(T[names[0]][0],key=lambda p:-at(names[0],p)*T[names[0]][0][p][2]): print(f'{p:28}{at(names[0],p):18.1f}'+''.join(f'{at(n,p):10.1f} {at(n,p)-at(names[0],p):+6.1f} ({part(n,p,0)-part(names[0],p,0):+.1f} {part(n,p,1)-part(names[0],p,1):+.1f})' for n in names[1:]))
    print('sum of the passes: '+', '.join(f'{n} {sum(x[1] for x in sorted(got[n],key=lambda x:x[0])[:3])/3:.0f}' for n in names))
