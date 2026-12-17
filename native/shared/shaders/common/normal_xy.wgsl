// Two-channel normals: the arrays `bloom-cook texture-array --normal-xy` writes.
//
// The file holds x and y only, so a block spends its bits on two channels instead of four, and z is
// rebuilt here. The two block families hold them in different places:
//   BC5:       (x, y, 0, 1)   blue does not exist, so every sample of it is exactly 0
//   ASTC 4x4:  (x, x, x, y)   blue is x, and the cooker lets no texel of it be 0
// A filtered sample mixes texels with weights that are not negative, so blue stays 0 in the one and
// above 0 in the other. That tells them apart; a game does not need to know which file was loaded.
// Only for arrays of that kind: a normal map of three channels has z in blue and needs no help.
//
//   let texel = textureSample(normal_array, albedo_array_samp, uv, layer);
//   let n = normal_from_xy(texel);   // the whole normal
//   let slope = normal_xy(texel);    // or x and y alone, each from -1 to 1
//
// The whole normal has length 1 and z >= 0, in tangent space. It is rebuilt AFTER filtering: where
// neighbouring normals differ much, it is a little flatter or steeper than the average of the whole
// normals would be. Blending layers shortens it again, so normalize after a blend.
fn normal_xy(texel: vec4<f32>) -> vec2<f32> {
  return vec2<f32>(texel.r, select(texel.a, texel.g, texel.b == 0.0)) * 2.0 - 1.0;
}

fn normal_from_xy(texel: vec4<f32>) -> vec3<f32> {
  let xy = normal_xy(texel);
  // Filtering and compression can push x and y past the unit circle: no root of a negative number.
  return normalize(vec3<f32>(xy, sqrt(max(1.0 - dot(xy, xy), 0.0))));
}
