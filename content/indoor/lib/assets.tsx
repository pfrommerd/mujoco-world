// A build-wide registry of mesh, texture and material assets, rendered once into the
// world's <asset> section. Builders register by name; duplicates are shared.

import {values} from "./math.ts";

type Entry = {tag: string; attrs: Record<string, unknown>};

const entries = new Map<string, Entry>();

export function reset() { entries.clear(); }

/// `frame`: the file's reference frame (MJCF refpos/refquat), as source models give it.
export function mesh(name: string, file: string, scale?: number[], frame: {refpos?: string; refquat?: string} = {}) {
  if (!entries.has("mesh:" + name)) entries.set("mesh:" + name, {tag: "mesh", attrs: {name, file, scale, ...frame}});
  return name;
}

export function texture(name: string, file: string) {
  if (!entries.has("texture:" + name)) entries.set("texture:" + name, {tag: "texture", attrs: {name, file, type: "2d"}});
  return name;
}

export function material(name: string, attrs: Record<string, unknown>) {
  if (!entries.has("material:" + name)) entries.set("material:" + name, {tag: "material", attrs: {name, ...attrs}});
  return name;
}

export function render(): unknown[] {
  const order = ["texture", "material", "mesh"];
  return values(entries)
    .sort((a, b) => order.indexOf(a.tag) - order.indexOf(b.tag))
    .map(({tag, attrs}) => tag === "mesh" ? <mesh {...attrs}/> : tag === "texture" ? <texture {...attrs}/> : <material {...attrs}/>);
}

export function count() { return entries.size; }
