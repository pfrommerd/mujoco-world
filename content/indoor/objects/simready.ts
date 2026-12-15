// Converted NVIDIA SimReady assets (tools/simready.py writes the meshes and records,
// tools/index_assets.py the catalog module). Meshes are normalised to metres, z up,
// with the origin at the bottom centre. Collision is a set of convex parts.
import {exists} from "mjcf";
import {COLLISION} from "@robots/groups.ts";
import CATALOG from "../data/simready.ts";
import {Part} from "../lib/part.tsx";
import {Rand} from "../lib/rand.ts";
import * as assets from "../lib/assets.tsx";
import {r4} from "../lib/math.ts";

export type SimReadyAsset = {
  name: string;
  class: string;
  category: string;
  tags: string[];
  extent: number[];
  visual: string;
  texture: string | null;
  rgba: number[];
  collision: string[];
  mass: number;
  source: string;
  /// Turned 90 degrees about z to fit a footprint.
  turned?: boolean;
};

const ALL = CATALOG as unknown as SimReadyAsset[];
let available: SimReadyAsset[] | undefined;

/// Converted assets whose files are installed.
export function simreadyAssets(): SimReadyAsset[] {
  if (!available) available = ALL.length && exists(ALL[0].visual) ? ALL : [];
  return available;
}

/// A SimReady asset of one of `classes` whose extent can be scaled to `size` within
/// 25% per axis (uniformly, optionally turned 90 degrees about z), or undefined.
export function simreadyFor(classes: string[], size: number[], rand: Rand, tolerance = 0.25): SimReadyAsset | undefined {
  const ok = (extent: number[]) => {
    const s = Math.min(...extent.map((e, i) => size[i] / Math.max(e, 1e-6)));
    return extent.every((e, i) => Math.abs(e * s - size[i]) <= size[i] * tolerance + 0.02);
  };
  const fits: SimReadyAsset[] = [];
  for (const a of simreadyAssets().filter(a => classes.includes(a.class) || classes.includes(a.category))) {
    if (ok(a.extent)) fits.push(a);
    else if (ok([a.extent[1], a.extent[0], a.extent[2]])) fits.push({...a, turned: true});
  }
  return fits.length ? rand.choice(fits) : undefined;
}

const extentOf = (a: SimReadyAsset) => (a.turned ? [a.extent[1], a.extent[0], a.extent[2]] : a.extent);
export const fitScale = (a: SimReadyAsset, size: number[]) => Math.min(...extentOf(a).map((e, i) => size[i] / Math.max(e, 1e-6)));

/// Add the asset's visual and collision meshes to `part`, scaled to fit `size` (or
/// unscaled). Static parts keep collision geoms massless; `collide: false` adds the visual
/// only (the caller supplies collision).
export function simreadyBody(part: Part, asset: SimReadyAsset, size?: number[], isStatic = false, collide = true) {
  const s = size ? r4(fitScale(asset, size)) : 1;
  const key = `${asset.name}_${Math.round(s * 1000)}`;
  const scale = [s, s, s];
  let material: string;
  if (asset.texture) {
    assets.texture(`sr_tex_${asset.name}`, asset.texture);
    material = assets.material(`sr_mat_${asset.name}`, {texture: `sr_tex_${asset.name}`, rgba: [1, 1, 1, 1], specular: 0.3, shininess: 0.3});
  } else {
    material = assets.material(`sr_mat_${asset.name}`, {rgba: asset.rgba, specular: 0.3, shininess: 0.3});
  }
  const quat = asset.turned ? [0.7071, 0, 0, 0.7071] : undefined;
  part.mesh(assets.mesh(`sr_vis_${key}`, asset.visual, scale), {material, collide: false, group: 1, quat});
  const volume = asset.extent.reduce((p, e) => p * e * s, 1);
  const density = isStatic ? undefined : r4(Math.min(2000, Math.max(50, (asset.mass * s ** 3) / Math.max(volume * 0.4, 1e-5))));
  if (collide) asset.collision.forEach((file, i) => {
    part.mesh(assets.mesh(`sr_col_${key}_${i}`, file, scale), {...COLLISION, density, quat});
  });
  return s;
}
