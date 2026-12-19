#include "material_abi.wgsl"
struct Planted {
    @location(0) position:vec3<f32>,
    @location(1) normal:vec3<f32>,
    @location(2) color:vec4<f32>,
    @location(3) uv:vec2<f32>,
    @location(7) offset:vec3<f32>,
    @location(8) angle:f32,
    @location(9) scale:f32,
    @location(10) tint:vec4<f32>,
    @location(11) extra:vec3<f32>,
}
struct Varyings {
    @builtin(position) clip:vec4<f32>,
    @location(0) color:vec3<f32>,
    @location(1) uv:vec2<f32>,
    @location(2) n:vec3<f32>,
}
fn rotate(v:vec3<f32>,a:f32)->vec3<f32>{
    return vec3<f32>(cos(a)*v.x+sin(a)*v.z,v.y,cos(a)*v.z-sin(a)*v.x);
}
@vertex fn vs_main(v:Planted)->Varyings {
    let pos=rotate(v.position,v.angle)*v.scale+v.offset+vec3<f32>(5,0,-3);
    return Varyings(view.view_proj*vec4<f32>(pos,1),v.tint.rgb*v.color.rgb,v.uv,rotate(v.normal,v.angle));
}
@fragment fn fs_main(v:Varyings)->OpaqueOut {
    let tex=textureSampleLevel(albedo_array,albedo_array_samp,v.uv,0,0.0);
    let leaf=v.uv.x>=0.0;
    if leaf && tex.a<0.5 {discard;}
    let c=v.color*select(vec3<f32>(1),tex.rgb,leaf);
    let nl=dot(v.n,view.sun_dir.xyz);
    let sun=select(max(nl,0.0),max(nl,-0.45*nl),leaf);
    let hdr=c*(view.ambient.xyz*view.ambient.w+sun*view.sun_color.rgb*view.sun_dir.w/3.141593);
    return OpaqueOut(vec4<f32>(hdr,1),vec2<f32>(0,0.92),vec2<f32>(0),vec4<f32>(c,0));
}
