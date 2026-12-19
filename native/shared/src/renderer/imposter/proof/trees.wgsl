#include "material_abi.wgsl"
#include "common/pbr.wgsl"

fn env_mip_count() -> f32 { return f32(textureNumLevels(env_tex)); }

struct Planted {
    @location(0) position:vec3f,
    @location(1) normal:vec3f,
    @location(2) color:vec4f,
    @location(3) uv:vec2f,
    @location(7) offset:vec3f,
    @location(8) angle:f32,
    @location(9) scale:f32,
    @location(10) tint:vec4f,
}
struct Varyings {
    @builtin(position) clip:vec4f,
    @location(0) color:vec3f,
    @location(1) uv:vec2f,
    @location(2) pos:vec3f,
}
@vertex fn vs_main(v:Planted)->Varyings {
    let c=cos(v.angle);
    let s=sin(v.angle);
    let p=v.position;
    let pos=vec3f(c*p.x+s*p.z,p.y,c*p.z-s*p.x)*v.scale+v.offset;
    return Varyings(view.view_proj*vec4f(pos,1),v.tint.rgb*v.color.rgb,v.uv,pos);
}
@fragment fn fs_main(v:Varyings)->OpaqueOut {
    let tex=textureSampleLevel(albedo_array,albedo_array_samp,v.uv,0,0.0);
    let leaf=v.uv.x>=0.0;
    if leaf && tex.a<0.5 {discard;}
    let c=v.color*select(vec3f(1),tex.rgb,leaf);
    let transmission=select(vec3f(0),vec3f(0.20,0.265,0.007),leaf);
    let hdr=c*view.ambient.xyz*view.ambient.w*(1.0+transmission);
    let hazed=imposter_atmosphere(hdr,v.pos,view.camera_pos.xyz);
    return OpaqueOut(vec4f(hazed,1),vec2f(0,0.92),vec2f(0),vec4f(c,0));
}
