// Local coordinates are relative to the centre, in sphere diameters.
struct Params {
    vp: mat4x4<f32>,
    previous: mat4x4<f32>,
    grid: vec4<f32>, // columns, hemisphere, cutoff, orthographic
    eye: vec4<f32>, // xyz eye or light direction, w frame index modulo 64
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var base: texture_2d_array<f32>;
@group(0) @binding(2) var surface: texture_2d_array<f32>;
@group(0) @binding(3) var depths: texture_2d_array<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct Input {
    @location(0) centre: vec4<f32>,
    @location(1) previous: vec4<f32>,
    @location(2) rotations: vec4<f32>,
    @location(3) indices: vec4<f32>,
    @location(4) weights: vec4<f32>,
    @location(5) sun: vec4<f32>,
};
struct Quad {
    @builtin(position) clip: vec4<f32>,
    @location(0) plane: vec3<f32>,
    @location(1) @interpolate(flat) centre: vec4<f32>,
    @location(2) @interpolate(flat) previous: vec4<f32>,
    @location(3) @interpolate(flat) rotations: vec4<f32>,
    @location(4) @interpolate(flat) indices: vec4<f32>,
    @location(5) @interpolate(flat) weights: vec4<f32>,
    @location(6) @interpolate(flat) sun: vec4<f32>,
};
fn yaw(v: vec3<f32>, cs: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v.xz, cs), v.y, dot(v.zx, cs * vec2<f32>(1,-1)));
}
fn oct_normal(xz: vec2<f32>) -> vec3<f32> {
    let y = 1.0 - abs(xz.x) - abs(xz.y);
    let unfolded = xz - select(vec2<f32>(-1),vec2<f32>(1),xz>=vec2<f32>(0))*max(-y,0.0);
    return normalize(vec3<f32>(unfolded.x,y,unfolded.y));
}
fn basis(d: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0,1,0),vec3<f32>(0,0,1),abs(d.y)>0.999);
    let x = normalize(cross(up,d));
    return mat3x3<f32>(x,cross(d,x),d);
}
fn capture_basis(layer: i32) -> mat3x3<f32> {
    let g = i32(params.grid.x);
    let uv = vec2<f32>(vec2<i32>(layer%g,layer/g)) * (2.0/f32(g-1)) - 1.0;
    let hemi = vec2<f32>(uv.x+uv.y,uv.x-uv.y)*0.5;
    return basis(oct_normal(select(uv,hemi,params.grid.y>0.0)));
}
fn world(p: vec3<f32>, c: vec4<f32>, cs: vec2<f32>) -> vec3<f32> {
    return c.xyz + yaw(p,cs)*c.w;
}
@vertex fn vs(v: Input, @builtin(vertex_index) id: u32) -> Quad {
    let corners=array<vec2<f32>,6>(vec2<f32>(-1,-1),vec2<f32>(1,-1),vec2<f32>(1,1),
        vec2<f32>(1,1),vec2<f32>(-1,1),vec2<f32>(-1,-1));
    let dir = select(params.eye.xyz-v.centre.xyz, params.eye.xyz, params.grid.w>0.0);
    let b = basis(normalize(yaw(dir, v.rotations.xy*vec2<f32>(1,-1))));
    let plane = b*vec3<f32>(corners[id]*0.5,0);
    let clip = params.vp * vec4<f32>(world(plane,v.centre,v.rotations.xy),1);
    return Quad(clip,plane,v.centre,v.previous,v.rotations,v.indices,v.weights,v.sun);
}

fn address(p: vec3<f32>, b: mat3x3<f32>) -> vec2<f32> {
    return vec2<f32>(dot(p,b[0]),-dot(p,b[1]))+0.5;
}
fn pixel(uv: vec2<f32>, level: i32) -> vec2<i32> {
    let size = vec2<i32>(textureDimensions(depths,level));
    return clamp(vec2<i32>(uv*vec2<f32>(size)), vec2<i32>(0), size-1);
}
struct Hit {
    base: vec4<f32>,
    n: vec3<f32>,
    rough: f32,
    ao: f32,
    t: f32,
    leaf: f32,
};
fn hit(p: vec3<f32>, ray: vec3<f32>, layer: i32, level: i32) -> Hit {
    let b = capture_basis(layer);
    let slope = max(0.25,dot(ray,b[2]));
    let uv0 = address(p,b);
    let z0 = abs(textureLoad(depths,pixel(uv0,level),layer,level).x);
    let step = select(0.0,(z0-0.5-dot(p,b[2]))/slope,z0>0.0);
    let uv = address(p+step*ray,b);
    let px = pixel(uv,level);
    let depth = textureLoad(depths,px,layer,level).x;
    let z = abs(depth);
    var c = textureSampleLevel(base,linear_sampler,uv,layer,f32(level));

    if z==0.0 || any(abs(uv-0.5)>vec2<f32>(0.5)) { c.a=0.0; }
    let s = textureLoad(surface,px,layer,level);
    let n = oct_normal((s.ra*255.0-128.0)/127.0);
    var t = (z-0.5-dot(p,b[2]))/slope;
    if params.grid.y>0.0 && dot(n,ray)>0.35 {
        let size = f32(textureDimensions(depths,level).x);
        let xy = (vec2<f32>(px)+0.5)/size-0.5;
        let centre = b*vec3<f32>(xy.x,-xy.y,z-0.5);
        let corrected = dot(centre-p,n)/dot(ray,n);
        t += clamp(corrected-t,-1.0/size,1.0/size);
    }
    return Hit(c,n,s.g,s.b,
        t,select(0.0,1.0,depth<0.0));
}
fn mip(p: vec3<f32>) -> i32 {
    let extent = max(length(dpdx(p)),length(dpdy(p)))*f32(textureDimensions(base).x);
    return clamp(i32(round(log2(max(1.0,extent)))),0,i32(textureNumLevels(base))-1);
}
// Area mips and view blending soften a mask twice. Use a stable
// contour, with extra allowance for a minified crown.
fn survives(a: f32, leaf: f32, level: i32) -> bool {
    let mask_cutoff=select(0.39,0.30,level>=2);
    return a>=select(params.grid.z,mask_cutoff,leaf>0.5);
}
@fragment fn caster(q: Quad) -> @builtin(frag_depth) f32 {
    let level=mip(q.plane);
    if q.sun.w==0.0 { discard; }
    let ray=yaw(params.eye.xyz,q.rotations.xy*vec2<f32>(1,-1));
    let h=hit(q.plane,ray,i32(q.sun.x),level);
    if !survives(h.base.a,h.leaf,level) { discard; }
    let pos=world(q.plane+ray*h.t,q.centre,q.rotations.xy);
    let clip=params.vp*vec4<f32>(pos,1);
    return clamp(clip.z/clip.w,0.0,1.0);
}

fn visibility(p: vec3<f32>, n:vec3<f32>, layer: i32) -> f32 {
    let b=capture_basis(layer);
    let size=f32(textureDimensions(depths).x);
    // Offset the receiver before projection, like the live cascade
    // filter. A depth-only offset leaves a displaced grazing silhouette.
    let receiver=p+select(vec3<f32>(0),n/size,params.grid.y>0.0);
    let uv=address(receiver,b);
    let ref_z=0.5+dot(receiver,b[2]);
    let coord=uv*size-0.5;
    let nd=dot(n,b[2]);
    var lit=0.0;
    for(var i=0;i<4;i++){
        let corner=vec2<f32>(f32(i%2),f32(i/2));
        let delta=corner-fract(coord);
        let tap=vec2<i32>(floor(coord)+corner);
        let z=abs(textureLoad(depths,clamp(tap,vec2<i32>(0),vec2<i32>(i32(size)-1)),layer,0).x);
        var bias=1.0/size;
        if params.grid.y>0.0 && nd>0.05 {
            let dp=(delta.x*b[0]-delta.y*b[1])/size;
            bias=(0.45/size-dot(dp,n))/nd;
        }
        let weight=1.0-abs(delta);
        lit+=select(0.0,weight.x*weight.y,z<=ref_z+bias+0.00048828125);
    }
    return lit;
}
fn dissolved(d: f32, frag: vec2<f32>) -> bool {
    let p = floor(frag) + 5.588238 * params.eye.w;
    let n = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    return select((n < d), (n >= 1.0 + d), d < 0.0);
}
struct Color {
    @location(0) hdr: vec4<f32>,
    @location(1) material: vec2<f32>,
    @location(2) velocity: vec2<f32>,
    @location(3) albedo: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};
@fragment fn camera(q: Quad) -> Color {
    let level=mip(q.plane);
    let inverse=q.rotations.xy*vec2<f32>(1,-1);
    let plane=world(q.plane,q.centre,q.rotations.xy);
    let ray=normalize(yaw(select(params.eye.xyz-plane,params.eye.xyz,params.grid.w>0.0),inverse));
    var hits: array<Hit,3>;
    var coverage=0.0;
    var front=-2.0;
    for(var i=0;i<i32(q.indices.w);i++){
        let h=hit(q.plane,ray,i32(q.indices[i]),level);
        hits[i]=h;
        let a=q.weights[i]*h.base.a;
        coverage+=a;
        if a>0.025 {front=max(front,h.t);}
    }
    let tolerance=2.0/f32(textureDimensions(depths,level).x);
    var sum=0.0;
    var color=vec3<f32>(0);
    var normal=vec3<f32>(0);
    var terms=vec4<f32>(0);
    for(var i=0;i<i32(q.indices.w);i++){
        let h=hits[i];
        if front-h.t>tolerance {continue;}
        let w=q.weights[i]*h.base.a;
        sum+=w;
        color+=w*h.base.rgb;
        normal+=w*h.n;
        terms+=w*vec4<f32>(h.rough,h.ao,h.t,h.leaf);
    }
    terms/=max(sum,0.00001);
    color/=max(sum,0.00001);
    let p=q.plane+ray*terms.z;
    let pos=world(p,q.centre,q.rotations.xy);
    let g=cross(dpdy(pos),dpdx(pos));
    if sum<=0.0 || !survives(coverage,terms.w,level) || dissolved(q.weights.w,q.clip.xy){discard;}
    let n=normalize(yaw(normal,q.rotations.xy));
    let v=yaw(ray,q.rotations.xy);
    let geo=select(v,normalize(g),dot(g,g)>1e-14);
    let l=normalize(lighting.light_dir.xyz);
    var shadow=1.0;
    let distance=-(lighting.shadow_view_matrix*vec4<f32>(pos,1)).z;
    if lighting.dir_light_count.y>0.5 {
        if distance<=lighting.shadow_cascade_splits.z {
            shadow=sample_shadow(pos,geo,q.clip.xy);
        } else {
            shadow=mix(visibility(p,normalize(normal),i32(q.sun.x)),visibility(p,normalize(normal),i32(q.sun.y)),q.sun.z);
        }
    }
    let direct=mix(lighting.point_light_count.y,1.0,shadow)*
        cloud_shadow_at_weather(pos,l,lighting.wind.xy,lighting.wind.w,lighting.cloud,lighting.weather.x);
    var sun=shade_pbr(n,v,l,lighting.light_color.rgb,lighting.light_dir.w,color,0.0,terms.x);
    var through=vec3<f32>(0);
    if terms.w>0.5 {
        through=min(LEAF_THROUGH_DEFAULT, (1.0-color)/max(color,vec3<f32>(0.0001)));
        let nl=dot(n,l);
        sun=color/PI*(max(nl,0.0)+through*max(-nl,0.0))*lighting.light_color.rgb*lighting.light_dir.w;
    }
    let strength=select(lighting.point_light_count.z,lighting.camera_pos.w,lighting.point_light_count.z<0.0);
    var sky=0.96*weather_sky_light(strength*textureSampleLevel(env_diffuse_tex,env_samp,
        seamless_equirect_uv(dir_to_equirect_uv(n)),0.0).rgb);
    if terms.w>0.5 {
        sky+=through*weather_sky_light(strength*textureSampleLevel(env_diffuse_tex,env_samp,
            seamless_equirect_uv(dir_to_equirect_uv(-n)),0.0).rgb);
    }
    var ambient=lighting.ambient.rgb*lighting.ambient.a*(1.0+through);
    if lighting.probe_origin.w>0.0 { ambient=indirect_irradiance(pos,n,ambient); }
    let hdr=direct*sun+color*(terms.y*sky*mix(0.35,1.0,shadow)+ambient);
    let clip=params.vp*vec4<f32>(pos,1);
    let prev=params.previous*vec4<f32>(world(p,q.previous,q.rotations.zw),1);
    // The rasterizer interpolates mesh depth, while this pass divides
    // a reconstructed clip position. Resolve depth ties on a minified
    // solid in favour of its front surface by one representable step.
    let z=clip.z/clip.w;
    let depth=select(z,bitcast<f32>(bitcast<u32>(z)-1u),level>0 && terms.w<=0.5 && z>0.0 && z<1.0);
    return Color(vec4<f32>(hdr,1),vec2<f32>(0,terms.x),
        (clip.xy/clip.w-prev.xy/max(prev.w,0.0001))*0.5,vec4<f32>(color,1.0-shadow),depth);
}
