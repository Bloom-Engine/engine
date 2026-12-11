"""Which gpu calls run every frame: report.py <audit.tsv> [<sites.md>] (absolute paths).

The every-frame set PF and the groups ED and CAP are decisions made from this output and the code, not computed;
look at them again when the code has changed."""
import sys,re,collections,subprocess
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../native/shared'))
rows=[]
for l in open(sys.argv[1]):
    t,fr,kind,site,calls,by,fs=l.rstrip('\n').split('\t')
    if not site.startswith('src/'): continue
    f,_,ln=site.rpartition(':'); ln=int(ln)
    if f=='src/renderer/mod.rs': ln-=(1 if ln>1983 else 0)+(1 if ln>12702 else 0)
    rows.append((t,int(fr),kind,f,ln,int(calls),int(by),[int(x) for x in fs.split(',')]))
bad={(t,fr) for t,fr,k,f,ln,c,b,fs in rows if f=='src/renderer/mod.rs' and 2060<ln<2100 and k=='create_shader_module' and fs[-1]>0}
src={}
def fn(f,ln):
    L=src.setdefault(f,open(f).read().split('\n'))
    for i in range(ln-1,-1,-1):
        m=re.match(r'\s*(pub(\([a-z: ]+\))? )?(const )?(unsafe )?(async )?fn (\w+)',L[i])
        if m and len(L[i])-len(L[i].lstrip())<=8: return m[6]
def intest(f,ln):
    if 'test' in f.split('/')[-1]: return True
    L=src.setdefault(f,open(f).read().split('\n'))
    for i,x in enumerate(L[:ln]):
        if re.match(r'\s*mod \w*tests? \{',x) or (x.strip()=='#[cfg(test)]' and re.match(r'\s*(pub(\(.*\))? )?mod \w+ \{',L[i+1])):
            ind=len(x)-len(x.lstrip()); e=next((j for j in range(i+2,len(L)) if L[j].startswith(' '*ind+'}')),len(L))
            if ln<=e+1: return True
    return False
K=['create_bind_group','create_view','create_buffer','create_buffer_init','create_texture','create_texture_with_data','create_sampler','create_command_encoder','create_blas','create_tlas','write_texture','write_buffer','begin_render_pass','begin_compute_pass']
static=collections.defaultdict(set)
for p in subprocess.run(['git','ls-files','src'],capture_output=True,text=True).stdout.split():
    if not p.endswith('.rs'): continue
    for i,x in enumerate(open(p).read().split('\n'),1):
        if x.strip().startswith('//'): continue
        for k in K:
            if re.search(r'[.:\s]'+k+r'\(',' '+x) and not re.search(r'fn '+k,x): static[k].add((p,i))
def near(s,k): # track_caller gives the method's line; same
    return s
for k in K:
    kk={'create_buffer_init':'create_buffer','create_texture_with_data':'create_texture'}.get(k,k)
    reached={(f,ln) for t,fr,a,f,ln,c,b,fs in rows if a==kk}
    prod={s for s in static[k] if not intest(*s)}
    st=collections.defaultdict(list); oc=collections.defaultdict(list)
    for t,fr,a,f,ln,c,b,fs in rows:
        if a!=kk or (f,ln) not in static[k] or (t,fr) in bad or fr<12: continue
        late=[x for x in fs if 5<x<fr]
        if len(late)>=.8*(fr-6): st[(f,ln)].append((t,c/len(fs),b/len(fs)))
        elif len(late)>=1: oc[(f,ln)].append((t,len(late),fr))
    un=prod-reached
    print(f'\n=== {k}: sites {len(static[k])}, outside tests {len(prod)}, reached {len(prod&reached)}, every frame {len(st)}, later but not every frame {len(set(oc)-set(st))}, never reached {len(un)}')
    for s,v in sorted(st.items()): print('  F',f'{s[0]}:{s[1]}',fn(*s),'| runs',len(v),'calls',round(max(x[1] for x in v),1),'bytes',round(max(x[2] for x in v)), '|',v[0][0][-60:])
    if k.startswith('create') :
        for s,v in sorted(oc.items()):
            if s not in st: print('  o',f'{s[0]}:{s[1]}',fn(*s),'|',[(x[0].split('::')[-1][:45],x[1],x[2]) for x in v[:2]])
        for s in sorted(un): print('  ?',f'{s[0]}:{s[1]}',fn(*s))
print('dropped runs with a second renderer',len(bad))
if len(sys.argv)>2:  # second argument: where to write the per-site list
    PF={'create_bind_group':{('src/renderer/impulse_field.rs',253),('src/renderer/refractive_reflections.rs',160),('src/renderer/material_system.rs',2199),('src/renderer/pt_dynamic_skin.rs',242)},'create_view':{('src/renderer/mod.rs',13253),('src/renderer/mod.rs',12963),('src/renderer/mod.rs',12969)}}
    CAP=lambda f,fnm:('diagnostics' in f or 'capture' in f or 'readback' in f or fnm in('capture_screenshot','dump_shadow_cascade','check'))
    ED={'create_scene_material_bg','create_scene_refractive_material_bg','create_scene_layered_refractive_material_bg','create_scene_layered_pbr_material_bg','create_scene_material_uniform','set_reflection_probe','rebuild_per_material_bg','set_material_texture_array','render_sobel_to_texture','render_glsl_fragment_to_texture','begin_texture_mode','replace_texture_no_mips','unload_texture','set_texture_filter'}
    o=open(sys.argv[2],'w'); tot={}
    for k in ['create_bind_group','create_view','create_buffer','create_buffer_init','create_texture','create_texture_with_data']:
        kk={'create_buffer_init':'create_buffer','create_texture_with_data':'create_texture'}.get(k,k)
        reached={(f,ln) for t,fr,a,f,ln,c,b,fs in rows if a==kk}
        cl=collections.defaultdict(list)
        for s in sorted(static[k]):
            if intest(*s): cl['T'].append(s); continue
            f,ln=s; n=fn(*s) or ''
            if f.endswith('graph/frame_plan.rs'): continue
            if f=='src/ffi_core/draw.rs': n='begin_texture_mode'
            c='F' if s in PF.get(k,()) else 'D' if CAP(f,n) else 'G' if n in ED else 'C'
            cl[c].append(s)
        tot[k]={c:len(v) for c,v in cl.items()}
        o.write(f'\n## `{k}`\n\n')
        for c,h in (('F','Every frame'),('G','On a game call or a content edit'),('D','Diagnostics and captures'),('C','Cached: once, on load, growth, resize or a new plan')):
            if not cl[c]: continue
            by=collections.defaultdict(list)
            for f,ln in cl[c]: by[f[4:]].append(f'{ln}'+('' if (f,ln) in reached else '*'))
            o.write(f'**{h} ({len(cl[c])})**: '+'; '.join(f'`{f}` '+', '.join(v) for f,v in by.items())+'\n\n')
    print(tot)
    for k in ['create_bind_group','create_view','create_buffer','create_buffer_init','create_texture']:
        kk={'create_buffer_init':'create_buffer'}.get(k,k)
        lng={(f,ln) for t,fr,a,f,ln,c,b,fs in rows if a==kk and fr>=12 and (t,fr) not in bad}
        anyr={(f,ln) for t,fr,a,f,ln,c,b,fs in rows if a==kk}
        p={s for s in static[k] if not intest(*s)}
        so=sorted((p&anyr)-lng); print(k,'long',len(p&lng),'short only',len(so),'not run',len(p-anyr), [f'{f[4:]}:{l} {fn(f,l)}' for f,l in so] if k in('create_bind_group','create_view') else '')
