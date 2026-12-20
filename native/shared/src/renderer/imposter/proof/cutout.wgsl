#include "material_abi.wgsl"
#include "common/pbr.wgsl"
#include "common/shadows.wgsl"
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
    @location(0) color:vec4<f32>,
    @location(1) uv:vec2<f32>,
    @location(2) n:vec3<f32>,
    @location(3) world:vec3<f32>,
    @location(4) tint:vec3<f32>,
}
fn rotate(v:vec3<f32>,a:f32)->vec3<f32>{
    return vec3<f32>(cos(a)*v.x+sin(a)*v.z,v.y,cos(a)*v.z-sin(a)*v.x);
}
@vertex fn vs_main(v:Planted)->Varyings {
    let pos=rotate(v.position,v.angle)*v.scale+v.offset+vec3<f32>(5,0,-3);
    return Varyings(view.view_proj*vec4<f32>(pos,1),v.color,v.uv,rotate(v.normal,v.angle),pos,v.tint.rgb);
}
// Two separate alpha-dependent blocks and a shadow lookup after the cut-out test.
@fragment fn fs_main(v:Varyings)->OpaqueOut {
    let leaf=v.uv.x>=0.0;
    var base=v.color.rgb;
    if leaf {
        let tex=textureSampleLevel(albedo_array,albedo_array_samp,v.uv,0,0.0);
        if tex.a<0.5 {discard;}
        base=tex.rgb;
    }
    let to_cam=view.camera_pos.xyz-v.world;
    let eye=to_cam/max(length(to_cam),1e-4);
    var gn=normalize(v.n);
    if dot(gn,eye)<0.0 {gn=-gn;}
    var n=gn;
    if leaf {
        let tn=textureSampleLevel(normal_array,albedo_array_samp,v.uv,0,0.0).xyz*2.0-1.0;
        n=normalize(gn+0.05*tn);
    }
    let albedo=clamp(base*v.tint,vec3<f32>(0.0),vec3<f32>(0.9));
    let sh=sample_sun_shadow_n(v.world,vec3<f32>(0.0,1.0,0.0));
    let l=normalize(view.sun_dir.xyz);
    var lit=view.ambient.rgb*view.ambient.a*albedo;
    if leaf {
        lit=lit+leaf_through_light(n,l,albedo,vec3<f32>(0.2,0.26,0.01),view.sun_color.rgb*view.sun_dir.w)*mix(0.03,1.0,sh);
    } else {
        lit=lit+albedo*view.sun_color.rgb*view.sun_dir.w*max(dot(n,l),0.0)/3.141593*mix(0.03,1.0,sh);
    }
    return OpaqueOut(vec4<f32>(lit,1),vec2<f32>(0,0.92),vec2<f32>(0),vec4<f32>(albedo,1.0-sh));
}
