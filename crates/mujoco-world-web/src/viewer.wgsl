struct Light {
  vector: vec4<f32>,
  ambient: vec4<f32>,
  diffuse: vec4<f32>,
}
struct Scene {
  transform: mat4x4<f32>,
  lights: array<Light, 8>,
}
@group(0) @binding(0) var<uniform> scene: Scene;

struct Input {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) model_x: vec4<f32>,
  @location(3) model_y: vec4<f32>,
  @location(4) model_z: vec4<f32>,
  @location(5) model_w: vec4<f32>,
  @location(6) rotation_x: vec4<f32>,
  @location(7) rotation_y: vec4<f32>,
  @location(8) rotation_z: vec4<f32>,
  @location(9) rgba: vec4<f32>,
}
struct Surface {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) rgba: vec4<f32>,
  @location(2) world_position: vec3<f32>,
}

@vertex
fn vertex(in: Input) -> Surface {
  let model = mat4x4(in.model_x, in.model_y, in.model_z, in.model_w);
  let orientation = mat3x3(in.rotation_x.xyz, in.rotation_y.xyz, in.rotation_z.xyz);
  var out: Surface;
  let world = model * vec4(in.position, 1.0);
  out.position = scene.transform * world;
  out.world_position = world.xyz;
  out.normal = orientation * in.normal;
  out.rgba = in.rgba;
  return out;
}

@fragment
fn fragment(in: Surface) -> @location(0) vec4<f32> {
  var shade = vec3(0.0);
  let normal = normalize(in.normal);
  for (var i = 0u; i < 8u; i++) {
    let light = scene.lights[i];
    let delta = light.vector.xyz - in.world_position * light.vector.w;
    let direction = delta * inverseSqrt(max(dot(delta, delta), 1e-12));
    shade += light.ambient.xyz + light.diffuse.xyz * max(dot(normal, direction), 0.0);
  }
  return vec4(in.rgba.rgb * shade, in.rgba.a);
}
