import sys, re, collections
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'attr.py')).read().rsplit('\nmain()', 1)[0]
exec(src)
def short(s):
    s = re.sub(r'\s+\(in .*', '', s); s = re.sub(r'\s+\+ [\d,.]+.*', '', s)
    m = re.findall(r'\d+([A-Za-z_][A-Za-z0-9_]*)', s) if s.startswith('_R') else None
    return ('::'.join(m[-3:]) if m else s)[:70]
OPS = [('finish: replay render passes','encode_render_pass'),('finish: replay compute passes','encode_compute_pass'),('finish: accel structure build','build_acceleration'),('finish: other','command_encoder_finish'),
       ('write_buffer/texture (staging+copy)','write_buffer'),('write_buffer/texture (staging+copy)','write_texture'),('submit','queue_submit'),('submit','Queue6submit'),
       ('poll/maintain (bookkeeping)','maintain'),('poll/maintain (bookkeeping)','device_poll'),('create_bind_group','create_bind_group'),('create/destroy buffer','create_buffer'),('create/destroy buffer','destroy_buffer'),
       ('surface acquire/present','get_current_texture'),('surface acquire/present','present'),('pass recording (begin/draw/set)','render_pass'),('pass recording (begin/draw/set)','RenderPass'),('pass recording (begin/draw/set)','ComputePass')]
for path in sys.argv[1:]:
    threads = parse(path)
    t = [t for t in threads if 'main-thread' in t and not t.endswith('#total')][0]
    total = threads[t + '#total']
    tab = collections.defaultdict(collections.Counter); cat = collections.Counter(); sleepers = collections.Counter(); bufcallers = collections.Counter()
    for n, st in threads[t]:
        k, _ = bucket(st)
        syms = [s for s, l in st]
        if k == 'idle':
            # kernel calls made by the driver count as driver; real sleeps stay idle
            if any('sleep' in s for s in syms) or not any(is_driver(s, l) for s, l in st):
                if any('sleep' in s for s in syms):
                    eng = next((short(s) for s in reversed(syms) if 'bloom' in s), '?')
                    sleepers[eng] += n
                cat['idle'] += n; continue
            k = 'metal-driver' if any(is_wgpu(s) for s in syms) else 'metal-driver (no wgpu)'
        cat[k] += n
        if k in ('wgpu', 'metal-driver', 'objc-by-wgpu'):
            op = 'other wgpu'
            for name, key in OPS:
                if any(key in s for s in syms): op = name; break
            tab[op][k] += n
            if any('create_buffer' in s or 'destroy_buffer' in s for s in syms):
                eng = next((short(s) for s in reversed(syms) if 'bloom_shared' in s), 'wgpu internal')
                bufcallers[eng] += n
    busy = total - cat['idle']
    print(f'\n##### {path.split("/")[-1]}: main thread {total} samples, busy {busy} ({100*busy/total:.0f}%), idle {cat["idle"]}')
    for k, n in cat.most_common():
        if k != 'idle': print(f'  {k:24s} {n:5d}  {100*n/busy:5.1f}% of busy')
    print('  -- under wgpu calls, by operation:      wgpu-own  objc  driver   total(% of busy)')
    for op, c in sorted(tab.items(), key=lambda x: -sum(x[1].values())):
        tt = sum(c.values()); print(f'  {op:38s} {c["wgpu"]:6d} {c["objc-by-wgpu"]:5d} {c["metal-driver"]:6d}   {tt:5d} ({100*tt/busy:4.1f}%)')
    print('  -- sleeping on main thread, by engine caller:', sleepers.most_common(4))
    print('  -- buffer create/destroy by engine caller:', bufcallers.most_common(6))
