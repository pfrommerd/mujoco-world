struct Light {
  vector: vec4<f32>,
  direction_cutoff: vec4<f32>,
  attenuation_exponent: vec4<f32>,
  ambient: vec4<f32>,
  diffuse: vec4<f32>,
  specular: vec4<f32>,
  shadow_transform: mat4x4<f32>,
}
struct Scene {
  transform: mat4x4<f32>,
  lights: array<Light, 8>,
  unproject: mat4x4<f32>,
  eye_ambient: vec4<f32>,
}
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var shadow_maps: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var<uniform> shadow_transform: mat4x4<f32>;

struct Material {
  mapping: vec4<f32>,
  lighting: vec4<f32>,
}
@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var cube: texture_cube<f32>;
@group(1) @binding(2) var material_sampler: sampler;
@group(1) @binding(3) var<uniform> material: Material;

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
  @location(10) uv: vec2<f32>,
}
struct Surface {
  @builtin(position) position: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) rgba: vec4<f32>,
  @location(2) world_position: vec3<f32>,
  @location(3) local_position: vec3<f32>,
  @location(4) uv: vec2<f32>,
  @location(5) @interpolate(flat) scale: vec3<f32>,
}

fn world_position(in: Input) -> vec4<f32> {
  let model = mat4x4(in.model_x, in.model_y, in.model_z, in.model_w);
  let half_length = in.rotation_x.w;
  if (half_length >= 0.0) {
    let offset = sign(in.position.z) * half_length * in.rotation_z.xyz;
    return model * vec4(in.normal, 1.0) + vec4(offset, 0.0);
  }
  return model * vec4(in.position, 1.0);
}

@vertex
fn shadow_vertex(in: Input) -> @builtin(position) vec4<f32> {
  return shadow_transform * world_position(in);
}

@vertex
fn vertex(in: Input) -> Surface {
  let orientation = mat3x3(in.rotation_x.xyz, in.rotation_y.xyz, in.rotation_z.xyz);
  var out: Surface;
  out.uv = in.uv;
  out.local_position = in.position;
  out.scale = vec3(length(in.model_x.xyz), length(in.model_y.xyz), length(in.model_z.xyz));
  let half_length = in.rotation_x.w;
  if (half_length >= 0.0) {
    let cap = sign(in.position.z);
    let local = in.normal;
    out.scale.z += half_length;
    let z = (out.scale.x * local.z + cap * half_length) / max(out.scale.z, 1e-20);
    out.local_position = vec3(local.xy, z);
  }
  let world = world_position(in);
  out.position = scene.transform * world;
  out.world_position = world.xyz;
  out.normal = orientation * in.normal;
  out.rgba = in.rgba;
  return out;
}

fn shadow_visibility(light: Light, world: vec3<f32>) -> f32 {
  let layer = i32(light.ambient.w) - 1;
  if (layer < 0) {
    return 1.0;
  }
  let clip = light.shadow_transform * vec4(world, 1.0);
  if (clip.w <= 0.0) {
    return 1.0;
  }
  let projected = clip.xyz / clip.w;
  if (any(abs(projected.xy) >= vec2(1.0)) || projected.z < 0.0 || projected.z > 1.0) {
    return 1.0;
  }
  var uv = projected.xy * vec2(0.5, -0.5) + vec2(0.5);
  let size = vec2<f32>(textureDimensions(shadow_maps));
  if (size.x > 2.0) {
    uv = (uv * (size - 2.0) + 1.0) / size;
  }
  return textureSampleCompareLevel(shadow_maps, shadow_sampler, uv, layer, projected.z);
}

fn shade_surface(in: Surface, receive_shadows: bool) -> vec4<f32> {
  var shade = vec3(material.lighting.x + scene.eye_ambient.w);
  var highlights = vec3(0.0);
  let normal = normalize(in.normal);
  let to_eye = scene.eye_ambient.xyz - in.world_position;
  let viewer = to_eye * inverseSqrt(max(dot(to_eye, to_eye), 1e-12));
  for (var i = 0u; i < 8u; i++) {
    let light = scene.lights[i];
    let delta = light.vector.xyz - in.world_position * light.vector.w;
    let distance_squared = dot(delta, delta);
    let direction = delta * inverseSqrt(max(distance_squared, 1e-12));
    var strength = 1.0;
    if (light.vector.w != 0.0) {
      let alignment = -dot(direction, light.direction_cutoff.xyz);
      if (alignment < light.direction_cutoff.w) {
        continue;
      }
      let distance_terms = vec3(1.0, sqrt(distance_squared), distance_squared);
      strength = 1.0 / max(dot(light.attenuation_exponent.xyz, distance_terms), 1e-12);
      if (light.attenuation_exponent.w > 0.0) {
        strength *= pow(max(alignment, 0.0), light.attenuation_exponent.w);
      }
    }
    if (receive_shadows) {
      strength *= shadow_visibility(light, in.world_position);
    }
    let cosine = max(dot(normal, direction), 0.0);
    shade += (light.ambient.xyz + light.diffuse.xyz * cosine) * strength;
    if (cosine > 0.0) {
      let halfway = viewer + direction;
      let unit_halfway = halfway * inverseSqrt(max(dot(halfway, halfway), 1e-12));
      let alignment = max(dot(normal, unit_halfway), 0.0);
      let specular = select(pow(alignment, material.lighting.z), 1.0, material.lighting.z == 0.0);
      highlights += light.specular.xyz * (material.lighting.y * specular * strength);
    }
  }
  var texel = vec4(1.0);
  if (material.mapping.z == 1.0) {
    let repeat = material.mapping.xy * mix(vec2(1.0), in.scale.xy, material.mapping.w);
    texel = textureSample(image, material_sampler, in.uv * repeat);
  } else if (material.mapping.z == 2.0) {
    let direction = in.local_position * mix(vec3(1.0), in.scale, material.mapping.w);
    texel = textureSample(cube, material_sampler, direction);
  }
  return vec4(in.rgba.rgb * shade + highlights, in.rgba.a) * texel;
}

@fragment
fn fragment(in: Surface) -> @location(0) vec4<f32> {
  return shade_surface(in, true);
}

@fragment
fn fragment_transparent(in: Surface) -> @location(0) vec4<f32> {
  return shade_surface(in, false);
}

struct Sky {
  @builtin(position) position: vec4<f32>,
  @location(0) ndc: vec2<f32>,
}

@vertex
fn sky_vertex(@builtin(vertex_index) index: u32) -> Sky {
  let corners = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  let corner = corners[index];
  return Sky(vec4(corner, 1.0, 1.0), corner);
}

@fragment
fn sky_fragment(in: Sky) -> @location(0) vec4<f32> {
  let near = scene.unproject * vec4(in.ndc, 0.0, 1.0);
  let far = scene.unproject * vec4(in.ndc, 0.5, 1.0);
  let ray = far.xyz / far.w - near.xyz / near.w;
  return textureSample(cube, material_sampler, vec3(ray.x, ray.z, -ray.y));
}
