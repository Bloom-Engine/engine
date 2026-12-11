#!/usr/bin/env python3
"""Attribute simpleperf on-CPU samples (report_sample.py --show_callchain) per thread to wgpu / GPU driver / engine / game."""
import sys, re, collections
DRIVER = ('vulkan', 'adreno', 'libgsl', 'libllvm-glnext', 'libEGL', 'libGLES', 'kernel', 'libhwui', 'gralloc', 'libui.so', 'libgui.so', 'libbinder', 'libnativewindow', 'libvndksupport', 'libq3dtools', 'libCB.so', 'libdmabuf')
def is_wgpu(s): return 'wgpu_core' in s or 'wgpu_hal' in s or 'wgpu::' in s or 'naga::' in s or 'wgpu_types' in s or 'ash::' in s or 'gpu_alloc' in s or 'gpu_descriptor' in s
OPS = [('finish: replay render passes','encode_render_pass'),('finish: replay compute passes','encode_compute_pass'),('finish: other','command_encoder_finish'),
       ('write_buffer/texture','write_buffer'),('write_buffer/texture','write_texture'),('submit','queue_submit'),('submit','Queue::submit'),('submit','Queue6submit'),
       ('poll/maintain','maintain'),('poll/maintain','device_poll'),('create_bind_group','create_bind_group'),('create/destroy buffer','create_buffer'),
       ('surface acquire/present','get_current_texture'),('surface acquire/present','acquire'),('surface acquire/present','present'),('pass recording','render_pass'),('pass recording','RenderPass')]
threads = collections.defaultdict(list)
cur = None
for line in open(sys.argv[1], errors='replace'):
    if not line.strip():
        cur = None; continue
    if not line[0].isspace():
        m = re.match(r'(.+?)\s+(\d+)/(\d+)\s', line)
        cur = [] if m else None
        if m: threads[(m.group(1).strip(), m.group(3))].append(cur)
        continue
    if cur is not None:
        m = re.match(r'\s+[0-9a-f]+\s+(.*?)\s+\(([^)]*)\)\s*$', line)
        if m: cur.append((m.group(1), m.group(2)))
tot_all = sum(len(v) for v in threads.values())
print(f'threads {len(threads)}, on-CPU samples {tot_all}')
for (comm, tid), samples in sorted(threads.items(), key=lambda x: -len(x[1]))[:6]:
    cat = collections.Counter(); tab = collections.defaultdict(collections.Counter); leaves = collections.defaultdict(collections.Counter)
    for st in samples:              # leaf first
        if not st: continue
        syms = [s for s, d in st]
        wg = [i for i, s in enumerate(syms) if is_wgpu(s)]
        drv = [i for i, (s, d) in enumerate(st) if any(k in d for k in DRIVER)]
        if wg:
            k = 'gpu-driver/kernel' if (drv and drv[0] < wg[0]) else 'wgpu'
            op = 'other wgpu'
            for name, key in OPS:
                if any(key in s for s in syms): op = name; break
            tab[op][k] += 1
        elif drv and drv[0] == 0 and not any('bloom' in s for s in syms): k = 'driver/kernel (no wgpu)'
        elif any('JPH' in s for s in syms): k = 'jolt'
        elif any('bloom' in s.lower() for s in syms): k = 'engine'
        elif any('perry' in s.lower() or s.startswith('js_') for s in syms): k = 'game (Perry/TS)'
        else: k = 'other'
        cat[k] += 1; leaves[k][(st[0][0][:80], st[0][1].split('/')[-1][:24])] += 1
    n = len(samples)
    print(f'\n== thread {comm} ({tid}): {n} samples ({100*n/tot_all:.0f}% of all on-CPU)')
    for k, c in cat.most_common():
        print(f'   {k:26s} {c:6d} {100*c/n:5.1f}%')
        for (s, d), cc in leaves[k].most_common(5): print(f'         {cc:5d}  {s}  <{d}>')
    if tab:
        print('   -- under wgpu calls, by operation:        wgpu-own  driver   total')
        for op, c in sorted(tab.items(), key=lambda x: -sum(x[1].values())):
            print(f'   {op:38s} {c["wgpu"]:7d} {c["gpu-driver/kernel"]:7d} {sum(c.values()):7d} ({100*sum(c.values())/n:4.1f}%)')
