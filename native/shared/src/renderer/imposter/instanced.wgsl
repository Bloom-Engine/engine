// The same octahedral triangle as Spec::triangle, computed on the GPU.
struct Triangle {
    layers:vec3<u32>,
    weights:vec3<f32>,
}
fn triangle(d:vec3<f32>) -> Triangle {
    let g=u32(params.grid.x);
    let hemi=params.grid.y>0.0;
    let v=d.xz/max(abs(d.x)+abs(d.z)+select(abs(d.y),max(d.y,0.0),hemi),1e-8);
    var uv=v;
    if hemi {
        uv=vec2<f32>(v.x+v.y,v.x-v.y);
    } else if d.y<0.0 {
        uv=(1.0-abs(v.yx))*select(vec2<f32>(-1),vec2<f32>(1),v>=vec2<f32>(0));
    }
    let p=clamp(uv*0.5+0.5,vec2<f32>(0),vec2<f32>(1))*f32(g-1u);
    let ij=min(vec2<u32>(p),vec2<u32>(g-2u));
    let f=p-vec2<f32>(ij);
    let k=ij.x+g*ij.y;
    if ((ij.x<g/2u)==(ij.y<g/2u))!=hemi {
        if f.x+f.y<=1.0 {
            return Triangle(vec3<u32>(k,k+1u,k+g),vec3<f32>(1.0-f.x-f.y,f));
        }
        return Triangle(vec3<u32>(k+g+1u,k+g,k+1u),vec3<f32>(f.x+f.y-1.0,1.0-f));
    }
    if f.x>=f.y {
        return Triangle(vec3<u32>(k,k+1u,k+g+1u),vec3<f32>(1.0-f.x,f.x-f.y,f.y));
    }
    return Triangle(vec3<u32>(k,k+g,k+g+1u),vec3<f32>(1.0-f.y,f.y-f.x,f.x));
}
fn sun_pair(d:vec3<f32>)->vec3<f32>{
    let layers=triangle(d).layers;
    var best=vec2<f32>(-2);
    var pair=vec2<f32>(0);
    for(var i=0u;i<3u;i++){
        let score=dot(capture_basis(i32(layers[i]))[2],d);
        if score>best.x {
            best=vec2<f32>(score,best.x);
            pair=vec2<f32>(f32(layers[i]),pair.x);
        } else if score>best.y {
            best.y=score;
            pair.y=f32(layers[i]);
        }
    }
    let a=acos(clamp(best,vec2<f32>(-1),vec2<f32>(1)));
    return vec3<f32>(pair,a.x/max(a.x+a.y,1e-6));
}
@vertex fn split_vs(@location(7) pos:vec3<f32>,@location(8) angle:f32,
    @location(9) scale:f32,@location(10) tint:vec4<f32>,@location(12) cut:f32,
    @builtin(vertex_index) id:u32)->Quad {
    let cs=vec2<f32>(cos(angle),sin(angle));
    let inv=cs*vec2<f32>(1,-1);
    let centre=vec4<f32>(pos+yaw(params.sphere.xyz,cs)*scale,params.sphere.w*scale);
    let eye=select(params.eye.xyz-centre.xyz,params.eye.xyz,params.grid.w>0.0);
    let tri=triangle(yaw(eye,inv));
    let sun=sun_pair(yaw(params.light.xyz,inv));
    var q=quad(Input(centre,centre,vec4<f32>(cs,cs),vec4<f32>(vec3<f32>(tri.layers),3),
        vec4<f32>(tri.weights,cut),vec4<f32>(sun,-1)),id);
    q.tint=tint.rgb;
    return q;
}
