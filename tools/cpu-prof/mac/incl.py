import sys, re, collections
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'attr.py')).read().rsplit('\nmain()', 1)[0]
exec(src)
threads = parse(sys.argv[1])
main_t = [t for t in threads if 'main-thread' in t and not t.endswith('#total')][0]
total = threads[main_t + '#total']
rows = threads[main_t]
def short(s):
    s = re.sub(r'\s+\(in .*', '', s); s = re.sub(r'\s+\+ [\d,.]+.*', '', s)
    m = re.findall(r'\d+([A-Za-z_][A-Za-z0-9_]*)', s) if s.startswith('_R') else None
    return ('::'.join(m[-4:]) if m else s)[:90]
print('main thread samples', total)
# idle by nearest interesting ancestor
idle = collections.Counter(); busy_leaf = collections.Counter(); incl = collections.Counter()
KEYS = ['queue_submit','Queue6submit','encode_render_pass','encode_compute_pass','create_bind_group','write_buffer','write_texture','Device4wait','device_poll','maintain','get_current_texture','present','build_acceleration','rebuild_acceleration_structures','begin_render_pass','end_drawing','render_frame','create_buffer','destroy_buffer','command_encoder_finish','copy_buffer','enter_blit','memory_init','triage_submissions','js_','main_ts','nextDrawable','waitUntilCompleted','waitUntilScheduled','commit','drop_glue','bloom_end_drawing','bloom_begin_drawing']
for n, st in rows:
    k, owner = bucket(st)
    seen = set()
    for s, l in st:
        for key in KEYS:
            if key in s and key not in seen:
                seen.add(key); incl[key] += n
    if k == 'idle':
        anc = next((short(s) for s, l in reversed(st[:-1]) if s.startswith('_R') or s.startswith('-[') ), st[-1][0])
        idle[anc] += n
    else:
        busy_leaf[(k, short(st[-1][0]) + ' <' + st[-1][1][:14] + '>')] += n
print('\nIDLE on main thread by nearest named caller:')
for a, n in idle.most_common(14): print(f'  {n:5d} {100*n/total:5.1f}%  {a}')
print('\nINCLUSIVE (any frame on stack contains key), % of main-thread wall:')
for a, n in incl.most_common(): print(f'  {n:5d} {100*n/total:5.1f}%  {a}')
print('\nTOP BUSY LEAVES:')
for (k, a), n in busy_leaf.most_common(45): print(f'  {n:5d} {k:14s} {a}')
