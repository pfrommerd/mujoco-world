// All benchmark tasks. Each family module registers its tasks with `defineTask`.
import {TASKS, TaskDef} from "./dsl.ts";
import "./kitchen_articulation.ts";
import "./kitchen_store.ts";
import "./kitchen_dishes.ts";
import "./kitchen_cooking.ts";
import "./kitchen_table.ts";
import "./kitchen_tidy.ts";
import "./office.ts";
import "./living.ts";
import "./bedroom.ts";
import "./bathroom.ts";
import "./laundry.ts";
import "./commercial.ts";
import "./house.ts";

export {TASKS};

export function findTask(key: string): TaskDef {
  const t = TASKS.find(x => x.id === key || x.name === key);
  if (!t) throw new Error(`Unknown task ${key}; ${TASKS.length} tasks are defined (K001-W300)`);
  return t;
}
