"""usage: ipad_game.py <time-profile.xml> <first second> <last second> <frame ms>: the game-update half of the game thread"""
import os, sys, re, collections
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ipad_attr.py')).read()
# reuse the parser: cut at the reporting part
head = src.split("dur = t1 - t0")[0]
exec(head)
frames = (float(sys.argv[3]) - float(sys.argv[2])) * 1000 / float(sys.argv[4])
v = [x for th, x in threads.items() if 'perry-game' in th][0]
def dem(s):
    if s.startswith('_R'):
        m = re.findall(r'\d+([A-Za-z_][A-Za-z0-9_]*)', s); return '::'.join(m[-3:]) if m else s
    return s
def kind(s):
    if s.startswith('perry_fn_'): return 'compiled TS function'
    if s.startswith('js_') or 'perry_runtime' in s or s.startswith('perry_'): return 'Perry runtime helper'
    return None
selfk = collections.Counter(); helpers = collections.Counter(); tsfn_incl = collections.Counter(); tsfn_self = collections.Counter()
ffi = collections.Counter(); ffi_self = collections.Counter(); gc = 0; total_game = 0
for w, st in v:
    syms = [s for s, b in st]
    if any(is_wgpu(s) for s in syms) or any('end_frame' in s or 'end_drawing' in s for s in syms): continue   # the render half
    # the game-update half
    total_game += w
    leaf = syms[0]
    if any('gc' in s.lower() and 'perry' in s.lower() for s in syms) or any(s.startswith('js_gc') or 'gc_malloc' in s or 'minor' in s.lower() and 'gc' in s.lower() for s in syms): gc += w
    # first bloom FFI entry up the stack
    fi = next((i for i, s in enumerate(syms) if s.startswith('bloom_')), None)
    if fi is not None:
        ffi[syms[fi]] += w
        if fi == 0: ffi_self[syms[0]] += w
        selfk['engine via FFI'] += w
    else:
        k = kind(leaf) or ('libsystem/other: ' + st[0][1][:18])
        selfk[k] += w
        if k == 'Perry runtime helper': helpers[dem(leaf)[:60]] += w
        if k == 'compiled TS function': tsfn_self[re.sub(r'^perry_fn_christiangames_bethlehem_game_src_', '', leaf)[:70]] += w
    seen = set()
    for s in syms:
        if s.startswith('perry_fn_') and s not in seen:
            seen.add(s); tsfn_incl[re.sub(r'^perry_fn_christiangames_bethlehem_game_src_', '', s)[:70]] += w
print(f'game-update half of the game thread: {total_game:.0f} ms = {total_game/frames:.2f} ms/frame   (GC-related: {gc/frames:.2f} ms/frame)')
print('\nwhere the time is (self):')
for k, c in selfk.most_common(8): print(f'  {c/frames:5.2f} ms/frame {100*c/total_game:5.1f}%  {k}')
print('\nPerry runtime helpers (self):')
for k, c in helpers.most_common(16): print(f'  {c/frames:5.2f} ms  {k}')
print('\ncompiled TS functions (self):')
for k, c in tsfn_self.most_common(12): print(f'  {c/frames:5.2f} ms  {k}')
print('\ncompiled TS functions (inclusive):')
for k, c in tsfn_incl.most_common(14): print(f'  {c/frames:5.2f} ms  {k}')
print(f'\nFFI entry points by inclusive time ({len(ffi)} distinct seen):')
for k, c in ffi.most_common(14): print(f'  {c/frames:5.2f} ms  {k}   (self in entry: {ffi_self[k]/frames:.2f})')

print('\n=== who calls the Perry runtime helpers (nearest compiled TS function), ms/frame')
callers = collections.Counter(); pair = collections.Counter()
for w, st in v:
    syms = [s for s, b in st]
    if any(is_wgpu(s) for s in syms) or any('end_frame' in s or 'end_drawing' in s for s in syms): continue
    if any(s.startswith('bloom_') for s in syms): continue
    if kind(syms[0]) != 'Perry runtime helper': continue
    c = next((re.sub(r'^perry_fn_(christiangames_bethlehem_game_src_|bloom_engine_bethlehem_perf_src_)', '', s) for s in syms if s.startswith('perry_fn_')), '?')
    callers[c[:60]] += w; pair[(c[:44], dem(syms[0])[-34:])] += w
for k, c in callers.most_common(14): print(f'  {c/frames:5.2f}  {k}')
print('\n=== top (function, helper) pairs')
for (a, b), c in pair.most_common(18): print(f'  {c/frames:5.2f}  {a:44s} {b}')
