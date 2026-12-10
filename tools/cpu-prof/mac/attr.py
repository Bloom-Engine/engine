#!/usr/bin/env python3
"""Attribute the samples of a macOS `sample` call graph to who owns the time.

For every thread, each sample's leaf stack is put in one bucket:
  idle          waiting (semaphores, mach_msg, sleep, vsync)
  wgpu          a wgpu/naga frame is on the stack and no Metal/driver frame is below it
  metal-driver  Metal.framework, the AGX driver, IOGPU, the kernel (below wgpu or not)
  objc-by-wgpu  objc_msgSend/retain/release whose caller is a wgpu frame
  engine        Bloom's own code (no wgpu frame on the stack)
  jolt, game (Perry/TypeScript), other
"""
import re, sys, collections

LINE = re.compile(r'^([ +!:|]*?)(\d+) (.+?)(?:  \(in ([^)]+)\))?(?:  ?\+ \d+)?(?:  \[0x[0-9a-f,x]+\])?\s*(?:[\w./+-]+:\d+)?\s*$')
IDLE = ('mach_msg', 'semaphore_wait', '__psynch_cvwait', '__psynch_mutexwait', 'nanosleep', '__ulock_wait',
        'kevent', '__workq_kernreturn', '__semwait_signal', 'start_wqthread', 'usleep', '__select', 'read$', '__sigsuspend')
DRIVER_LIBS = ('Metal', 'AGXMetal', 'IOGPU', 'IOKit', 'IOSurface', 'QuartzCore', 'libsystem_kernel', 'MetalTools',
               'CoreGraphics', 'IOAccelerator', 'libMTLCompiler', 'MTLCompiler')
OBJC = ('objc_msgSend', 'objc_retain', 'objc_release', 'objc_autorelease', 'objc_opt', 'objc_storeStrong')


def is_wgpu(sym):
    return ('wgpu_core' in sym or 'wgpu_hal' in sym or 'wgpu::' in sym or 'naga::' in sym or 'wgpu..' in sym
            or 'wgpu_types' in sym or '_wgpu' in sym and 'bloom' not in sym)


def is_driver(sym, lib):
    return any(lib.startswith(d) for d in DRIVER_LIBS) or sym.startswith('-[MTL') or sym.startswith('-[AGX') or sym.startswith('-[_MTL') or sym.startswith('-[IOGPU') or sym.startswith('-[CAMetal')


def bucket(stack):
    leaf_sym, leaf_lib = stack[-1]
    if any(leaf_sym.startswith(i) or i in leaf_sym for i in IDLE):
        return 'idle', None
    last_wgpu = -1
    for i, (s, l) in enumerate(stack):
        if is_wgpu(s):
            last_wgpu = i
    if last_wgpu >= 0:
        below = stack[last_wgpu + 1:]
        if any(is_driver(s, l) for s, l in below):
            return 'metal-driver', stack[last_wgpu][0]
        if below and any(below[0][0].startswith(o) for o in OBJC):
            return 'objc-by-wgpu', stack[last_wgpu][0]
        return 'wgpu', stack[last_wgpu][0]
    if any(is_driver(s, l) for s, l in stack):
        return 'metal-driver (no wgpu)', None
    if any('JPH' in s or 'bloom_jolt' in s for s, l in stack):
        return 'jolt', None
    for s, l in reversed(stack):
        if 'bloom' in s.lower():
            return 'engine', s
    if any('perry' in s.lower() or s.startswith('js_') or 'src_' in s for s, l in stack):
        return 'game (Perry/TS)', None
    return 'other', leaf_sym


def parse(path):
    threads = collections.OrderedDict()
    cur = None
    stack = []  # (depth, count, sym, lib, child_sum)
    out = None

    def close(to_depth):
        while stack and stack[-1][0] >= to_depth:
            d, c, s, l, ch = stack.pop()
            self_n = c - ch
            if self_n > 0:
                out.append((self_n, [(x[2], x[3]) for x in stack] + [(s, l)]))

    in_graph = False
    for raw in open(path, errors='replace'):
        line = raw.rstrip('\n')
        if line.startswith('Call graph:'):
            in_graph = True
            continue
        if not in_graph:
            continue
        if line.startswith('Total number in stack') or line.startswith('Sort by top of stack'):
            if out is not None:
                close(0)
            break
        m = LINE.match(line)
        if not m:
            continue
        prefix, cnt, sym, lib = m.group(1), int(m.group(2)), m.group(3).strip(), (m.group(4) or '')
        depth = len(prefix)
        if sym.startswith('Thread_'):
            if out is not None:
                close(0)
            cur = sym
            out = threads.setdefault(cur, [])
            stack = []
            threads[cur + '#total'] = cnt
            continue
        if out is None:
            continue
        close(depth)
        if stack:
            stack[-1][4] += cnt
        stack.append([depth, cnt, sym, lib, 0])
    return threads


def main():
    path = sys.argv[1]
    frames = float(sys.argv[2]) if len(sys.argv) > 2 else 0  # frames rendered during the sampling window
    threads = parse(path)
    names = [t for t in threads if not t.endswith('#total')]
    grand = collections.Counter()
    for t in names:
        total = threads[t + '#total']
        b = collections.Counter()
        owners = collections.defaultdict(collections.Counter)
        for n, st in threads[t]:
            k, owner = bucket(st)
            b[k] += n
            if owner:
                owners[k][owner[:110]] += n
        busy = total - b['idle']
        if busy < total * 0.01:
            continue
        print(f'\n== {t[:70]}  samples {total}, busy {busy} ({100*busy/total:.0f}%)')
        for k, n in b.most_common():
            if k == 'idle':
                continue
            ms = f'  {n/frames:.2f} ms/frame' if frames else ''
            print(f'   {k:24s} {n:6d}  {100*n/total:5.1f}% of wall{ms}')
            grand[k] += n
            if k in ('wgpu', 'objc-by-wgpu', 'metal-driver', 'engine', 'other'):
                for o, c in owners[k].most_common(14):
                    print(f'        {c:5d}  {o}')
    print('\n== all threads, busy samples (1 sample = 1 ms)')
    tot = sum(grand.values())
    for k, n in grand.most_common():
        ms = f'  {n/frames:.2f} ms/frame' if frames else ''
        print(f'   {k:24s} {n:6d}  {100*n/tot:5.1f}% of busy{ms}')


main()
