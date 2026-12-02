"""Differential tests and CPU wall-clock measurements for v04."""
import argparse, hashlib, json, os, platform, random, statistics, time
from pathlib import Path
import numpy as np
from transactions import Task, reference, optimistic, prepare, REGS, dependency_batch, scan_add


def ins(op,a,b,c=0): return (op,a,b,c)
def task(owner,regs,code): return Task(owner,tuple(regs)+(0,)*(REGS-len(regs)),tuple(code))


def check_suite(bits,seed=804):
    rng=random.Random(seed+bits); mask=(1<<bits)-1; cases=tasks_checked=comparisons=replays=aborts=0
    def check(mem,rights,ts):
        nonlocal cases,tasks_checked,comparisons,replays,aborts
        gold=reference(bits,mem,rights,ts)
        for mode,batch,adaptive in [('direct',1,False),('direct',8,False),('matrix',8,False),('fused',8,False),('fused',32,True),('dependency',8,False),('scan',8,False),('scan',32,True)]:
            injected=tuple(i for i in range(len(ts)) if i%7==0)
            if mode=='dependency': got,stats=dependency_batch(bits,mem,rights,ts,batch,abort=injected)
            elif mode=='scan': got,stats=scan_add(bits,mem,rights,ts,batch,abort=() if adaptive else injected)
            else: got,stats=optimistic(bits,mem,rights,ts,batch,mode,injected,adaptive)
            if got!=gold: raise AssertionError((bits,mem,rights,ts,mode,batch))
            assert stats['aborts']==(0 if mode=='scan' and adaptive else len(injected))
            assert stats['faults']==sum(not ok for ok,_ in gold[1])
            comparisons+=1; replays+=stats['replays']; aborts+=stats['aborts']
        cases+=1; tasks_checked+=len(ts)
    for initial in range(3):
        for p0 in range(4):
            for p1 in range(4):
                ops=[ins('LOAD',1,0),ins('STORE',0,1),ins('XADD',0,1)]
                for a in ops:
                    for b in ops: check([initial],[[p0],[p1]],[task(0,[0,1],[a]),task(1,[0,2],[b])])
    rights=[[3,3],[3,0],[1,2]]
    counter=task(0,[0,1],[ins('XADD',0,1)])
    gold=reference(bits,[0,0],rights,[counter,counter]); assert gold[0][0]==2
    naive=prepare(bits,[0,0],rights,[counter,counter],'fused')
    assert naive[0].writes[0]==naive[1].writes[0]==1
    check([0,0],rights,[counter,counter])
    check([mask,0],rights,[counter,counter,task(0,[0,2],[ins('STORE',0,1),ins('LOAD',2,0)])])
    fault=task(1,[0,7,1],[ins('STORE',0,1),ins('LOAD',3,2)])
    assert reference(bits,[9,1],rights,[fault])[0]==(9,1)
    check([9,1],rights,[fault,counter])
    check([0,0],rights,[task(0,[0,1],[ins('STORE',0,1)]),task(1,[0],[ins('LOAD',0,0),ins('LOAD',1,0)])])
    check([1,0],rights,[task(0,[0,0],[ins('STORE',0,1)]),task(1,[0],[ins('LOAD',0,0),ins('LOAD',1,0)])])
    check([0,1],rights,[task(0,[0,0,mask],[ins('CAS',0,0,2),ins('XADD',0,0)]),task(2,[1,9],[ins('STORE',0,1),ins('LOAD',2,0)])])
    check([0,0],rights,[task(0,[mask,3],[ins('STORE',0,1)]),task(0,[0,mask],[ins('SET',2,mask),ins('ADD',2,2),ins('ADDI',2,2),ins('MULI',1,mask)])])
    check([0,0],rights,[])
    for _ in range(160):
        mem=[rng.randrange(0,10) for _ in range(8)]
        acl=[[rng.randrange(4) for _ in mem] for _ in range(3)]
        ts=[]
        for _ in range(rng.randrange(1,25)):
            code=[]
            for _ in range(rng.randrange(1,15)):
                op=rng.choice(('SET','MOV','ADD','SUB','ADDI','MULI','ANDI','XOR','LOAD','STORE','XADD','CAS'))
                a=rng.randrange(REGS); b=rng.choice([rng.randrange(16),mask]) if op in ('SET','ADDI','MULI','ANDI') else rng.randrange(REGS)
                code.append(ins(op,a,b,rng.randrange(REGS) if op=='CAS' else 0))
            ts.append(task(rng.randrange(3),[rng.choice([rng.randrange(10),mask]) for _ in range(REGS)],code))
        check(mem,acl,ts)
    # Scan-specific: shared add chains, aliasing, permissions and computed addresses.
    for pattern in ('disjoint','mixed','hot'):
        mem,acl,ts=workload(bits,129,pattern,seed)
        check(mem,acl,ts)
        for size in (1,7,32,129):
            got,st=scan_add(bits,mem,acl,ts,size)
            assert not st['fallback'] and got==reference(bits,mem,acl,ts)
    for _ in range(40):
        mem=[rng.randrange(mask+1) for _ in range(5)]; acl=[[rng.randrange(4) for _ in mem] for _ in range(2)]
        a,b=rng.randrange(REGS),rng.randrange(REGS)
        code=[ins('ADDI',a,1),ins('XADD',a,b),ins('XOR',b,a),ins('MULI',a,mask)]
        ts=[task(rng.randrange(2),[rng.randrange(7) for _ in range(REGS)],code) for _ in range(19)]
        check(mem,acl,ts)
    for bad in (task(9,[0],[ins('LOAD',0,0)]),task(0,[0],[ins('STORE',8,0)]),task(0,[0],[ins('SET',0,mask+1)])):
        try: optimistic(bits,[0],[[3]],[bad])
        except ValueError: pass
        else: raise AssertionError('invalid task accepted')
    return dict(bits=bits,cases=cases,tasks=tasks_checked,comparisons=comparisons,replays=replays,aborts=aborts,invalid_tasks_rejected=3,stale_batch_negative_control=True)


def workload(bits,n,pattern,seed):
    rng=random.Random(seed); mem=[0]*64; rights=[[3]*64]; mask=(1<<bits)-1
    code=(ins('ADDI',1,3),ins('MULI',1,5),ins('ADD',1,2),ins('XOR',1,3),ins('XADD',0,1),ins('ADDI',1,7),ins('ADD',2,1))
    ts=[]
    for i in range(n):
        a=i%64 if pattern=='disjoint' else 0 if pattern=='hot' else rng.randrange(8 if (i//64)%2 else 64)
        ts.append(task(0,[a,rng.randrange(mask+1),rng.randrange(mask+1),rng.randrange(mask+1)],code))
    return mem,rights,ts


def measure(bits,n,pattern,seed,reps):
    mem,rights,ts=workload(bits,n,pattern,seed); gold=reference(bits,mem,rights,ts)
    configs={'serial':None,'direct32':(32,'direct',False),'matrix32':(32,'matrix',False),'fused32':(32,'fused',False),'adaptive32':(32,'fused',True),'dependency32':(32,'dependency',False),'scan32':(32,'scan',False),'scan1024':(1024,'scan',False)}
    funcs={}; stats={}
    for name,c in configs.items():
        if c is None: funcs[name]=lambda:reference(bits,mem,rights,ts); continue
        b,m,a=c
        def run(b=b,m=m,a=a):
            if m=='dependency':return dependency_batch(bits,mem,rights,ts,b)
            if m=='scan':return scan_add(bits,mem,rights,ts,b)
            return optimistic(bits,mem,rights,ts,b,m,adaptive=a)
        got,s=run(); assert got==gold; stats[name]=s; funcs[name]=run
    times={k:[] for k in funcs}; order=list(funcs); rng=random.Random(seed)
    for _ in range(reps):
        rng.shuffle(order)
        for k in order:
            t=time.perf_counter_ns(); funcs[k](); times[k].append(time.perf_counter_ns()-t)
    return dict(bits=bits,n=n,pattern=pattern,seed=seed,all_match=True,modes={k:dict(samples_ns=v,median_ms=statistics.median(v)/1e6,range_ms=[min(v)/1e6,max(v)/1e6],stats=stats.get(k)) for k,v in times.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');p.add_argument('--seed',type=int,default=804);p.add_argument('--reps',type=int,default=5);p.add_argument('--out',default='results.json');a=p.parse_args()
    if not __debug__ or a.reps<3: p.error('assertions required, reps >= 3')
    tests=[check_suite(b,a.seed) for b in (32,64)]; print(json.dumps(tests),flush=True)
    if a.test:return
    out=Path(a.out)
    if out.exists():p.error('output exists')
    benches=[]
    for b in (32,64):
        for n in (128,1024):
            for pat in ('disjoint','mixed','hot'):
                row=measure(b,n,pat,a.seed+n+b,a.reps);benches.append(row)
                print(b,n,pat,{k:round(v['median_ms'],3) for k,v in row['modes'].items()},flush=True)
    root=Path(__file__).resolve().parent
    env=dict(cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None),platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,affinity=sorted(os.sched_getaffinity(0)),clock='unfixed; perf_counter_ns wall time',threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},source_sha256={str(f.relative_to(root.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'transactions.py',root/'experiment.py',root.parent/'v03'/'machine.py')})
    with out.open('x') as f:json.dump(dict(status='PASS',environment=env,seed=a.seed,reps=a.reps,tests=tests,benchmarks=benches),f,indent=2);f.write('\n')

if __name__=='__main__': main()
