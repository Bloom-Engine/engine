// The state array is indexed by the original GPU buffer, never a compacted slot.
// Age is saturated after the hold. A negative camera factor denotes ortho.
struct Job {
    planes: array<vec4<f32>,6>,
    cameras: array<vec4<f32>,5>,
    origin_reach: vec4<f32>,
    // margin, bias, threshold, centre height (negative infinity for full sphere)
    lod: vec4<f32>,
    count: u32,
    initialized: u32,
    delta: f32,
    phase: u32,
};
struct State {
    far: u32,
    age: f32,
};
struct Light { planes: array<vec4<f32>,6> };
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> state: array<State>;
@group(0) @binding(3) var<storage, read_write> records: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> dissolve: array<f32>;
@group(0) @binding(6) var<uniform> lights: array<Light,3>;

fn visible(planes:array<vec4<f32>,6>,centre:vec3<f32>,scale:f32)->bool {
    let radius=job.origin_reach.w*abs(scale)+job.lod.x;
    for(var p=0u;p<6u;p++){
        let plane=planes[p];
        let n=length(plane.xyz);
        if n>0.0 && dot(plane.xyz,centre)+plane.w < -radius*n {return false;}
    }
    return true;
}
fn emit(i:u32, list:u32, cut:u32){
    let slot=atomicAdd(&args[5u*list+1u],1u);
    let at=list*job.count+slot;
    let a=source[i*3u];
    // The material adds its own origin. The quad needs a world position.
    records[at*3u]=select(a,vec4<f32>(a.xyz+job.origin_reach.xyz,a.w),(list&1u)!=0u);
    records[at*3u+1u]=source[i*3u+1u];
    records[at*3u+2u]=source[i*3u+2u];
    if list<2u { dissolve[at]=f32(cut); }
}
@compute @workgroup_size(64)
fn select_camera(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;
    if i>=job.count {return;}
    let centre=source[i*3u].xyz+job.origin_reach.xyz;
    let scale=source[i*3u+1u].x;
    var ppm=0.0;
    var supported=scale>0.0;
    for(var j=0u;j<5u;j++){
        let c=job.cameras[j];
        if c.w==0.0 {continue;}
        supported=supported && c.y>=centre.y+job.lod.w*scale;
        ppm=max(ppm,select(c.w/max(distance(centre,c.xyz),1.1920929e-7),-c.w,c.w<0.0));
    }
    ppm*=scale*job.lod.y;
    let limit=job.lod.z;
    var s=State(u32(ppm<limit),0.5);
    if i<job.initialized {
        s=state[i];
        s.age=min(0.5,s.age+job.delta);
        if s.age>=0.5 && select((ppm < 0.9*limit),(ppm > 1.1*limit),s.far!=0u) {
            s=State(1u-s.far,0.0);
        }
    }
    if !supported { s=State(0u,0.5); }
    state[i]=s;
    if !visible(job.planes,centre,scale) {return;}
    let t=min(1.0,s.age*4.0);
    // Exactly representable in f32: 17 bits for the inclusive 0..65536
    // boundary, six for phase and one for which level is coming in.
    let cut=(s.far<<23u) | (job.phase<<17u) | u32(round((1.0-t)*65536.0));
    if s.age<0.25 || s.far==0u {emit(i,0u,cut);}
    if s.age<0.25 || s.far==1u {emit(i,1u,cut);}
}
@compute @workgroup_size(64)
fn cull_lights(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;
    if i>=job.count {return;}
    let centre=source[i*3u].xyz+job.origin_reach.xyz;
    if !visible(lights[id.y].planes,centre,source[i*3u+1u].x) {return;}
    let s=state[i];
    let far=select(1u-s.far,s.far,s.age>=0.125);
    emit(i,2u+2u*id.y+far,0u);
}
