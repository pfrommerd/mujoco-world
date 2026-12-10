#include <mujoco/mujoco.h>

#include <math.h>
#include <stdio.h>

static void set_control(const mjModel* m, mjData* d, const char* name, mjtNum value) {
  int id = mj_name2id(m, mjOBJ_ACTUATOR, name);
  d->ctrl[m->actuator_ctrladr[id]] = value;
}

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  mj_loadPluginLibrary(argv[1]);
  if (!mjp_getPlugin("mujoco_world.osc", NULL) ||
      !mjp_getPlugin("mujoco_world.parallel_gripper", NULL) ||
      !mjp_getPlugin("mujoco_world.kinematic_position", NULL)) return 2;
  char error[1024] = {0};
  mjModel* m = mj_loadXML(argv[2], NULL, error, sizeof(error));
  if (!m) {
    fprintf(stderr, "%s\n", error);
    return 3;
  }
  mjData* d = mj_makeData(m);
  set_control(m, d, "arm_px", .14);
  set_control(m, d, "arm_pz", .2);
  set_control(m, d, "arm_qw", 1);
  set_control(m, d, "closure", 1);
  set_control(m, d, "cart_target", .2);
  for (int i = 0; i < 300; ++i) mj_step(m, d);
  mjData* copy = mj_copyData(NULL, m, d);
  mj_step(m, copy);
  int joint = mj_name2id(m, mjOBJ_JOINT, "cart_x");
  int ok = fabs(d->qpos[m->jnt_qposadr[joint]] - .2) < .01 && copy->time > d->time;
  mj_deleteData(copy);
  mj_deleteData(d);
  mj_deleteModel(m);
  return ok ? 0 : 4;
}
