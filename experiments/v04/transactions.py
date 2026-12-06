"""Shared-memory transaction model, CPU-only; deterministic ordered commit."""
from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v03'))
from machine import AFFINE, REGS, matrix

READ, WRITE = 1, 2

@dataclass(frozen=True)
class Task:
    owner: int
    regs: tuple
    code: tuple

@dataclass
class Pending:
    regs: tuple
    reads: set
    writes: dict
    ok: bool


def validate(bits, memory, rights, tasks):
    if bits not in (32, 64) or not memory or not rights:
        raise ValueError('invalid machine')
    mask = (1 << bits) - 1
    word = lambda x: type(x) is int and 0 <= x <= mask
    reg = lambda x: type(x) is int and 0 <= x < REGS
    if not all(map(word, memory)) or any(len(row) != len(memory) or any(type(x) is not int or not 0 <= x <= 3 for x in row) for row in rights):
        raise ValueError('invalid memory/permissions')
    for t in tasks:
        if type(t.owner) is not int or not 0 <= t.owner < len(rights) or len(t.regs) != REGS or not all(map(word, t.regs)) or not t.code or len(t.code) > 256:
            raise ValueError('invalid task')
        for op, a, b, c in t.code:
            if op in ('SET','ADDI','MULI','ANDI'):
                ok = reg(a) and word(b) and c == 0
            elif op in ('MOV','ADD','SUB','XOR','LOAD','STORE','XADD'):
                ok = reg(a) and reg(b) and c == 0
            elif op == 'CAS':
                ok = reg(a) and reg(b) and reg(c)
            else:
                ok = False
            if not ok: raise ValueError('invalid opcode or operands')


def reference(bits, memory, rights, tasks):
    """Independent serial semantics; a fault rolls back the entire task."""
    validate(bits, memory, rights, tasks)
    mask = (1 << bits) - 1; mem = list(memory); outcomes = []
    for t in tasks:
        r = list(t.regs); shadow = {}; good = True
        for op,a,b,c in t.code:
            if op == 'SET': r[a] = b
            elif op == 'MOV': r[a] = r[b]
            elif op == 'ADD': r[a] = (r[a]+r[b]) & mask
            elif op == 'SUB': r[a] = (r[a]-r[b]) & mask
            elif op == 'ADDI': r[a] = (r[a]+b) & mask
            elif op == 'MULI': r[a] = (r[a]*b) & mask
            elif op == 'XOR': r[a] ^= r[b]
            elif op == 'ANDI': r[a] &= b
            else:
                address = r[b] if op == 'LOAD' else r[a]
                need = READ if op == 'LOAD' else WRITE if op == 'STORE' else READ | WRITE
                if address >= len(mem) or rights[t.owner][address] & need != need:
                    good = False; break
                old = shadow.get(address,mem[address])
                if op == 'LOAD': r[a] = old
                elif op == 'STORE': shadow[address] = r[b]
                elif op == 'XADD': shadow[address] = (old+r[b]) & mask; r[b] = old
                elif op == 'CAS':
                    if old == r[b]: shadow[address] = r[c]
                    r[b] = old
        if good:
            for a,v in shadow.items(): mem[a] = v
        outcomes.append((good,tuple(r) if good else t.regs))
    return (tuple(mem),tuple(outcomes))


@lru_cache(maxsize=512)
def compile_code(bits, code, mode):
    result = []; i = 0
    while i < len(code):
        op,a,b,c = code[i]
        if mode != 'direct' and op in AFFINE:
            j = i+1
            if mode == 'fused':
                while j < len(code) and code[j][0] in AFFINE: j += 1
            transform = matrix(tuple(x[:3] for x in code[i:j]),bits)
            changed = np.flatnonzero(np.any(transform != np.eye(REGS+1,dtype=transform.dtype),axis=1))
            result.append(('matrix', transform[changed], changed)); i = j
        else:
            result.append((op,a,b,c)); i += 1
    return tuple(result)


def prepare(bits, mem, rights, tasks, mode):
    """Speculate on a snapshot; only private state and write logs are modified."""
    groups = defaultdict(list); result = [None]*len(tasks)
    dtype = np.dtype('uint'+str(bits)); mask = (1<<bits)-1
    for i,t in enumerate(tasks): groups[t.code].append(i)
    for code, indices in groups.items():
        ts = [tasks[i] for i in indices]; r = np.array([t.regs for t in ts],dtype=dtype)
        pending = [Pending(t.regs,set(),{},True) for t in ts]
        for inst in compile_code(bits,code,mode):
            ids = np.array([i for i,p in enumerate(pending) if p.ok],dtype=np.intp)
            if not len(ids): break
            if inst[0] == 'matrix':
                _, mat, changed = inst
                x = np.ones((len(ids),REGS+1),dtype=dtype); x[:,:REGS] = r[ids]
                r[np.ix_(ids,changed)] = x@mat.T
                continue
            op,a,b,c = inst
            if op == 'SET': r[ids,a] = b
            elif op == 'MOV': r[ids,a] = r[ids,b]
            elif op == 'ADD': r[ids,a] += r[ids,b]
            elif op == 'SUB': r[ids,a] -= r[ids,b]
            elif op == 'ADDI': r[ids,a] += dtype.type(b)
            elif op == 'MULI': r[ids,a] *= dtype.type(b)
            elif op == 'XOR': r[ids,a] ^= r[ids,b]
            elif op == 'ANDI': r[ids,a] &= dtype.type(b)
            else:
                for i in ids:
                    p = pending[i]; address = int(r[i,b if op == 'LOAD' else a])
                    need = READ if op == 'LOAD' else WRITE if op == 'STORE' else READ | WRITE
                    if address >= len(mem) or rights[ts[i].owner][address] & need != need:
                        p.ok = False; continue
                    if op == 'STORE': p.writes[address] = int(r[i,b]); continue
                    if address in p.writes: old = p.writes[address]
                    else: old = mem[address]; p.reads.add(address)
                    if op == 'LOAD': r[i,a] = old
                    elif op == 'XADD': p.writes[address] = (old+int(r[i,b]))&mask; r[i,b] = old
                    elif op == 'CAS':
                        if old == int(r[i,b]): p.writes[address] = int(r[i,c])
                        r[i,b] = old
        for i,p in enumerate(pending):
            if p.ok: p.regs = tuple(map(int,r[i]))
            else: p.writes.clear()
            result[indices[i]] = p
    return result


def optimistic(bits, memory, rights, tasks, batch=32, mode='fused', abort=(), adaptive=False):
    """Ordered validation: replay if earlier committed writes intersect reads."""
    validate(bits,memory,rights,tasks)
    if type(batch) is not int or batch < 1 or mode not in ('direct','matrix','fused'):
        raise ValueError('invalid configuration')
    abort = set(abort)
    if any(type(i) is not int or not 0 <= i < len(tasks) for i in abort): raise ValueError('invalid interrupt index')
    mem = list(memory); outcomes = []; stats = dict(replays=0,aborts=0,faults=0,batches=0,prepared=0,batch_sizes=[])
    i = 0; size = batch
    while i < len(tasks):
        group = tasks[i:i+size]; changed = set(); replay = 0
        staged = prepare(bits,mem,rights,group,mode)
        stats['prepared'] += len(group); stats['batches'] += 1; stats['batch_sizes'].append(len(group))
        for j,(t,p) in enumerate(zip(group,staged)):
            # The discarded speculative attempt must not change memory or registers.
            if i+j in abort or not p.reads.isdisjoint(changed):
                if i+j in abort: stats['aborts'] += 1
                if not p.reads.isdisjoint(changed): stats['replays'] += 1; replay += 1
                p = prepare(bits,mem,rights,[t],mode)[0]; stats['prepared'] += 1
            if p.ok:
                for a,v in p.writes.items(): mem[a] = v
                changed.update(p.writes)
            else: stats['faults'] += 1
            outcomes.append((p.ok,p.regs))
        i += len(group)
        if adaptive:
            if replay*4 > len(group): size = max(1,size//2)
            elif replay == 0: size = min(batch,size*2)
    return (tuple(mem),tuple(outcomes)),stats


def footprint(t):
    """Conservative static addresses, or None for a computed address."""
    dirty=set(); reads=set(); writes=set()
    for op,a,b,c in t.code:
        if op in ('LOAD','STORE','XADD','CAS'):
            reg=b if op=='LOAD' else a
            if reg in dirty: return None
            addr=t.regs[reg]
            if op!='STORE': reads.add(addr)
            if op!='LOAD': writes.add(addr)
            if op=='LOAD': dirty.add(a)
            elif op!='STORE': dirty.add(b)
        else: dirty.add(a)
    return reads,writes


def dependency_batch(bits,memory,rights,tasks,batch=32,mode='fused',abort=()):
    """Conservative RAW/WAR/WAW levels; unknown addresses use ordered replay."""
    validate(bits,memory,rights,tasks)
    if type(batch) is not int or batch<1 or mode not in ('direct','matrix','fused'): raise ValueError('invalid configuration')
    abort=set(abort)
    if any(type(i) is not int or not 0<=i<len(tasks) for i in abort): raise ValueError('invalid interrupt index')
    footprints=[footprint(t) for t in tasks]
    if any(f is None for f in footprints):
        out,stats=optimistic(bits,memory,rights,tasks,batch,mode,abort)
        stats['fallback']=True; return out,stats
    last_read={}; last_write={}; levels=defaultdict(list)
    for i,(reads,writes) in enumerate(footprints):
        level=1+max([0]+[last_write.get(a,0) for a in reads|writes]+[last_read.get(a,0) for a in writes])
        for a in reads: last_read[a]=max(level,last_read.get(a,0))
        for a in writes: last_write[a]=level
        levels[level].append(i)
    mem=list(memory); out=[None]*len(tasks); stats=dict(replays=0,aborts=0,faults=0,batches=0,prepared=0,batch_sizes=[],levels=len(levels),fallback=False)
    for level in sorted(levels):
        ids=levels[level]
        for start in range(0,len(ids),batch):
            part=ids[start:start+batch]; staged=prepare(bits,mem,rights,[tasks[i] for i in part],mode)
            stats['batches']+=1; stats['prepared']+=len(part); stats['batch_sizes'].append(len(part))
            for i,p in zip(part,staged):
                if i in abort:
                    p=prepare(bits,mem,rights,[tasks[i]],mode)[0]; stats['aborts']+=1; stats['prepared']+=1
                if p.ok:
                    for a,v in p.writes.items(): mem[a]=v
                else: stats['faults']+=1
                out[i]=(p.ok,p.regs)
    return (tuple(mem),tuple(out)),stats


def local_registers(bits,code,mode,r):
    """Pure register map; only used by the specialized scan path."""
    for inst in compile_code(bits,code,mode):
        if inst[0]=='matrix':
            _,mat,changed=inst
            x=np.ones((len(r),REGS+1),dtype=r.dtype); x[:,:REGS]=r
            r[:,changed]=x@mat.T
            continue
        op,a,b,c=inst
        if op=='SET': r[:,a]=b
        elif op=='MOV': r[:,a]=r[:,b]
        elif op=='ADD': r[:,a]+=r[:,b]
        elif op=='SUB': r[:,a]-=r[:,b]
        elif op=='ADDI': r[:,a]+=r.dtype.type(b)
        elif op=='MULI': r[:,a]*=r.dtype.type(b)
        elif op=='XOR': r[:,a]^=r[:,b]
        elif op=='ANDI': r[:,a]&=r.dtype.type(b)
        else: raise ValueError('not a register instruction')
    return r


def scan_add(bits,memory,rights,tasks,batch=32,mode='fused',abort=()):
    """Stable segmented prefix sum for exactly one XADD per homogeneous task.

    Other code, or injected aborts, goes through the general replay path.
    """
    validate(bits,memory,rights,tasks)
    if type(batch) is not int or batch<1 or mode not in ('direct','matrix','fused'): raise ValueError('invalid configuration')
    abort=tuple(abort); code=tasks[0].code if tasks else ()
    memops=[(i,op) for i,(op,*_) in enumerate(code) if op in ('LOAD','STORE','XADD','CAS')]
    if abort or len(memops)!=1 or memops[0][1]!='XADD' or any(t.code!=code for t in tasks):
        out,stats=optimistic(bits,memory,rights,tasks,batch,mode,abort)
        stats['fallback']=True; return out,stats
    pos=memops[0][0]; _,a,b,_=code[pos]; dtype=np.dtype('uint'+str(bits)); mem=np.array(memory,dtype=dtype); acl=np.array(rights,dtype=np.uint8)
    out=[]; stats=dict(replays=0,aborts=0,faults=0,batches=0,prepared=len(tasks),batch_sizes=[],fallback=False)
    for start in range(0,len(tasks),batch):
        group=tasks[start:start+batch]; r=np.array([t.regs for t in group],dtype=dtype)
        local_registers(bits,code[:pos],mode,r)
        addresses=r[:,a].copy(); ids=np.flatnonzero(addresses<len(mem)); owners=np.array([t.owner for t in group],dtype=np.intp)
        ids=ids[(acl[owners[ids],addresses[ids].astype(np.intp)]&3)==3]
        order=ids[np.argsort(addresses[ids],kind='stable')]; valid=np.zeros(len(group),bool); valid[ids]=True
        if len(order):
            addr=addresses[order].astype(np.intp); delta=r[order,b].copy(); cum=np.cumsum(delta,dtype=dtype)
            first=np.r_[0,np.flatnonzero(addr[1:]!=addr[:-1])+1]; ends=np.r_[first[1:],len(addr)]; lengths=ends-first
            offsets=np.zeros(len(first),dtype=dtype); offsets[1:]=cum[first[1:]-1]
            initial=mem[addr[first]].copy()
            r[order,b]=np.repeat(initial-offsets,lengths)+cum-delta
            mem[addr[first]]=initial+cum[ends-1]-offsets
        local_registers(bits,code[pos+1:],mode,r)
        rows=r.tolist()
        out.extend((bool(valid[i]),tuple(rows[i]) if valid[i] else t.regs) for i,t in enumerate(group))
        stats['faults']+=len(group)-len(ids); stats['batches']+=1; stats['batch_sizes'].append(len(group))
    return (tuple(map(int,mem)),tuple(out)),stats
