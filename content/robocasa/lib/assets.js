// RoboCasa's asset tree (robocasa/models/assets) spread over content bundles.
// Paths here are relative to that tree, as in RoboCasa's own configuration.
import {exists, load} from "mjcf";
import {dirname, join, parse} from "./et.js";

const PREFIXES = [
  ["textures/", "@robocasa/assets/robocasa-textures/textures/"],
  ["generative_textures/", "@robocasa/assets/robocasa-generative-textures/generative_textures/"],
  ["objects/objaverse/", "@robocasa/assets/robocasa-objaverse/objaverse/"],
  ["objects/lightwheel/", "@robocasa/assets/robocasa-objects-lightwheel/lightwheel/"],
];

/// The content URI of a RoboCasa asset path.
export function asset(rel) {
  rel = join("", rel);
  for (const [prefix, uri] of PREFIXES) {
    if (rel.startsWith(prefix)) return uri + rel.slice(prefix.length);
  }
  if (rel.startsWith("fixtures/")) {
    // Fixture models ship in the lightwheel bundle; procedural parts (cabinet
    // panels, handles, counters, accessories, registries) in the repository's.
    const lightwheel = "@robocasa/assets/robocasa-fixtures-lightwheel/" + rel;
    if (exists(lightwheel)) return lightwheel;
  }
  return "@robocasa/assets/robocasa-assets/" + rel;
}

/// The content URI of a robosuite asset path (robosuite/models/assets).
export const robosuite = rel => "@robocasa/assets/robosuite-assets/" + join("", rel);

/// A RoboCasa YAML/JSON file.
export const config = rel => load(asset(rel));

/// A RoboCasa MJCF file as a mutable tree, with asset files as content URIs.
export function xml(rel, uri = asset) {
  const root = parse(uri(rel));
  const base = dirname(rel);
  for (const node of root.iter()) {
    const file = node.get("file");
    if (file === null || file.startsWith("@") || file.includes("://")) continue;
    // Some RoboCasa models reference files above the asset root (e.g. cabinets/panel.xml's
    // "tex"); the builders replace those before use, so they stay unresolved here.
    const ups = file.split("/").filter(p => p === "..").length;
    if (ups > base.split("/").length) continue;
    node.set("file", uri(join(base, file)));
  }
  return root;
}
