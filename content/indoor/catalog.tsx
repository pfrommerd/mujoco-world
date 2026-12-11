// The task catalog as data: compiling this entry yields an empty model whose
// `indoor.catalog` custom text lists every task (id, name, family, tier, reach, arms,
// tags, provenance, instructions, roles, init and goal). Tools read it to enumerate
// tasks without executing scenes.
import {TASKS} from "./tasks/registry.ts";
import {EMBODIMENTS} from "@robots/embodiment";
import {STYLES} from "./look/materials.tsx";
import {ARCHETYPES} from "./plan/program.ts";

export default function Catalog() {
  const tasks = TASKS.map(t => ({
    id: t.id, name: t.name, family: t.family, tier: t.tier, reach: t.reach, arms: t.arms, tags: t.tags,
    provenance: t.provenance, instructions: t.instructions, roles: t.roles, init: t.init ?? [], goal: t.goal,
    rooms: t.rooms ?? [], start: t.start ?? null,
  }));
  const robots = Object.fromEntries(Object.entries(EMBODIMENTS).map(([k, v]) => [k, v]));
  const data = {version: 1, tasks, robots, styles: STYLES.map(s => s.name), archetypes: Object.keys(ARCHETYPES)};
  return <mujoco model="indoor_catalog">
    <custom><text name="indoor.catalog" data={JSON.stringify(data)}/></custom>
    <worldbody><geom type="plane" size={[1, 1, 0.1]}/></worldbody>
  </mujoco>;
}
