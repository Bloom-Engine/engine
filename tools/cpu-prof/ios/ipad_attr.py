#!/usr/bin/env python3
"""Attribute an exported xctrace time-profile table (tp.xml) per thread to wgpu / Metal driver / engine / game."""
import sys, re, collections
import xml.etree.ElementTree as ET
path, t0, t1, frame_ms = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
ids = {}
def res(e):
    r = e.get('ref')
    if r is not None: return ids[r]
    i = e.get('id')
    if i is not None: ids[i] = e
    return e
DRV = ('Metal', 'AGXMetal', 'IOGPU', 'IOKit', 'IOSurface', 'QuartzCore', 'libsystem_kernel', 'MetalTools', 'CoreGraphics', 'IOAccelerator', 'kernel', 'AGX')
def is_wgpu(s): return 'wgpu_core' in s or 'wgpu_hal' in s or 'wgpu::' in s or 'naga::' in s or 'wgpu_types' in s or '4wgpu' in s
OPS = [('finish: replay render passes','encode_render_pass'),('finish: replay compute passes','encode_compute_pass'),('finish: accel build','build_acceleration'),('finish: other','command_encoder_finish'),
       ('write_buffer/texture (staging+copy)','write_buffer'),('write_buffer/texture (staging+copy)','write_texture'),('submit','queue_submit'),('submit','Queue6submit'),('submit','Queue::submit'),
       ('poll/maintain','maintain'),('poll/maintain','device_poll'),('create_bind_group','create_bind_group'),('create/destroy buffer','create_buffer'),('create/destroy buffer','destroy_buffer'),
       ('surface acquire/present','get_current_texture'),('surface acquire/present','present'),('pass recording','render_pass'),('pass recording','RenderPass'),('pass recording','ComputePass')]
threads = collections.defaultdict(list)
states = collections.Counter(); idle = [0.0]
bt_cache = {}
for ev, row in ET.iterparse(path, events=('end',)):
    if row.get('id') is not None: ids[row.get('id')] = row
    if row.tag != 'row': continue
    t = None; th = None; stack = None; w = 1.0; state = 'Running'
    for c in row:
        e = res(c)
        if c.tag == 'sample-time': t = int(e.text) / 1e9
        elif c.tag == 'thread': th = e.get('fmt')
        elif c.tag == 'thread-state': state = e.text
        elif c.tag == 'weight': w = int(e.text) / 1e6
        elif c.tag in ('backtrace', 'tagged-backtrace'):
            key = c.get('ref') or c.get('id')
            if key in bt_cache: stack = bt_cache[key]
            else:
                stack = []
                for f in e.iter('frame'):
                    fe = res(f)
                    b = fe.find('binary'); bn = ''
                    if b is not None: bn = res(b).get('name') or ''
                    stack.append((fe.get('name') or '?', bn))
                bt_cache[key] = stack
    if t is not None and stack and t0 <= t <= t1:
        states[state] += 1
        if state == 'Running' and not any(k in stack[0][0] for k in ('__semwait_signal', 'semaphore_wait', '__psynch_cvwait', '__ulock_wait', 'nanosleep')): threads[th].append((w, stack))
        elif 'perry-game' in (th or ''): idle[0] += w
dur = t1 - t0; frames = dur * 1000 / frame_ms
tot = sum(w for v in threads.values() for w, _ in v)
print('states', dict(states), 'game-thread waiting samples (ms):', idle[0])
print(f'window {t0}-{t1}s, ~{frames:.0f} frames at {frame_ms} ms; on-CPU total {tot:.0f} ms = {tot/frames:.1f} ms/frame over all threads')
def short(s): return re.sub(r'\s+', ' ', s)[:88]
for th, v in sorted(threads.items(), key=lambda x: -sum(w for w, _ in x[1]))[:4]:
    n = sum(w for w, _ in v)
    cat = collections.Counter(); tab = collections.defaultdict(collections.Counter); leaves = collections.defaultdict(collections.Counter)
    for w, st in v:   # leaf first
        syms = [s for s, b in st]
        wg = [i for i, s in enumerate(syms) if is_wgpu(s)]
        drv = [i for i, (s, b) in enumerate(st) if any(b.startswith(d) for d in DRV) or s.startswith('-[MTL') or s.startswith('-[AGX') or s.startswith('-[IOGPU')]
        if wg:
            first = wg[0]
            if drv and drv[0] < first: k = 'metal-driver'
            elif first > 0 and syms[0].startswith('objc_'): k = 'objc-by-wgpu'
            else: k = 'wgpu'
            op = 'other wgpu'
            for name, key in OPS:
                if any(key in s for s in syms): op = name; break
            tab[op][k] += w
        elif drv: k = 'metal-driver (no wgpu)'
        elif any('JPH' in s for s in syms): k = 'jolt'
        elif any('bloom' in s.lower() for s in syms):
            k = 'engine (called from game TS)' if any('perry' in s.lower() or '_ts__' in s or s.startswith('js_') for s in syms[1:]) and not any('end_frame' in s or 'end_drawing' in s for s in syms) else 'engine'
        elif any('perry' in s.lower() or s.startswith('js_') or '_ts__' in s for s in syms): k = 'game (Perry/TS)'
        else: k = 'other'
        cat[k] += w; leaves[k][(short(syms[0]), st[0][1][:22])] += w
    print(f'\n== {th}: {n:.0f} ms on-CPU = {n/frames:.2f} ms/frame ({100*n/tot:.0f}% of all)')
    for k, c in cat.most_common():
        print(f'   {k:30s} {c:7.0f} ms {100*c/n:5.1f}%  {c/frames:5.2f} ms/frame')
        for (s, b), cc in leaves[k].most_common(6): print(f'          {cc:5.0f}  {s}  <{b}>')
    if tab:
        print('   -- under wgpu calls, by operation:        wgpu-own   objc  driver   total ms/frame')
        for op, c in sorted(tab.items(), key=lambda x: -sum(x[1].values())):
            s = sum(c.values()); print(f'   {op:38s} {c["wgpu"]:7.0f} {c["objc-by-wgpu"]:6.0f} {c["metal-driver"]:7.0f}   {s/frames:5.2f}  ({100*s/n:4.1f}%)')
