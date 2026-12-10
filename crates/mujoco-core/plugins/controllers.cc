#include <mujoco/mujoco.h>
#include <mujoco/mjplugin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(mjVERSION_HEADER == 4000001, "Build this plugin against MuJoCo 4.0.1");

namespace {

enum class Kind { Osc, Gripper, Kinematic };

const char* const kOsc[] = {"joints", "outputs", "controls", "site", "limits",
                           "kp", "damping", "null_kp", "coupled"};
const char* const kGripper[] = {"joints", "outputs", "controls", "ranges", "kp", "kv", "force"};
const char* const kKinematic[] = {"joints", "outputs", "kp", "kv"};

struct Joint {
  int qpos;
  int dof;
  int output;
};

struct Controller {
  std::vector<Joint> joints;
  std::vector<int> controls;
  std::vector<mjtNum> limits;
  std::vector<mjtNum> ranges;
  int site = -1;
  mjtNum kp = 0, kv = 0, force = 0, damping = 0, null_kp = 0;
  bool coupled = false;

  // Scratch buffers are allocated once per mjData.
  std::vector<mjtNum> mass, factor, jacobian, inverse_jacobian;
  std::vector<mjtNum> basis, column, site_jacobian, work, posture;
};

std::string Config(const mjModel* m, int instance, const char* key) {
  const char* value = mj_getPluginConfig(m, instance, key);
  return value ? value : "";
}

std::vector<std::string> Words(const std::string& value) {
  std::istringstream stream(value);
  std::vector<std::string> words;
  for (std::string word; stream >> word;) words.push_back(word);
  return words;
}

mjtNum Number(const std::string& word, const char* key) {
  std::size_t end = 0;
  mjtNum value = std::stod(word, &end);
  if (end != word.size() || !std::isfinite(value)) throw std::runtime_error(key);
  return value;
}

mjtNum Gain(const mjModel* m, int instance, const char* key, mjtNum fallback) {
  auto value = Config(m, instance, key);
  mjtNum result = value.empty() ? fallback : Number(value, key);
  if (result < 0) throw std::runtime_error(std::string(key) + " must be nonnegative");
  return result;
}

std::vector<mjtNum> Numbers(const mjModel* m, int instance, const char* key, std::size_t size) {
  auto words = Words(Config(m, instance, key));
  if (words.size() != size) throw std::runtime_error(std::string(key) + " has the wrong length");
  std::vector<mjtNum> result;
  for (const auto& word : words) result.push_back(Number(word, key));
  return result;
}

int Id(const mjModel* m, mjtObj type, const std::string& name) {
  int id = mj_name2id(m, type, name.c_str());
  if (id < 0) throw std::runtime_error("unknown object '" + name + "'");
  return id;
}

int Actuator(const mjModel* m, int instance, const std::string& name) {
  int id = Id(m, mjOBJ_ACTUATOR, name);
  if (m->actuator_plugin[id] != instance || m->actuator_ctrlnum[id] != 1 ||
      m->actuator_outnum[id] != 1 || m->actuator_actnum[id] != 0 ||
      m->actuator_trntype[id] != mjTRN_JOINT) {
    throw std::runtime_error("'" + name + "' must be a stateless scalar joint actuator in this instance");
  }
  return id;
}

Controller* Data(mjData* d, int instance) {
  return reinterpret_cast<Controller*>(d->plugin_data[instance]);
}

template <Kind kind>
int Init(const mjModel* m, mjData* d, int instance) {
  try {
    const auto names = Words(Config(m, instance, "joints"));
    const auto outputs = Words(Config(m, instance, "outputs"));
    if (names.empty() || names.size() != outputs.size()) {
      throw std::runtime_error("joints and outputs must be nonempty lists of equal length");
    }
    auto data = std::make_unique<Controller>();
    std::vector<int> actuator_ids;
    for (std::size_t i = 0; i < names.size(); ++i) {
      int joint = Id(m, mjOBJ_JOINT, names[i]);
      int dof = m->jnt_dofadr[joint];
      int actuator = Actuator(m, instance, outputs[i]);
      int output = m->actuator_outadr[actuator];
      if ((m->jnt_type[joint] != mjJNT_HINGE && m->jnt_type[joint] != mjJNT_SLIDE) ||
          std::any_of(data->joints.begin(), data->joints.end(), [dof](const Joint& j) { return j.dof == dof; }) ||
          m->actuator_trnid[2 * actuator] != joint || m->actuator_gear[6 * output] != 1) {
        throw std::runtime_error("each output must drive its distinct scalar joint with unit gear");
      }
      data->joints.push_back({m->jnt_qposadr[joint], dof, output});
      actuator_ids.push_back(actuator);
      if constexpr (kind == Kind::Kinematic) data->controls.push_back(m->actuator_ctrladr[actuator]);
    }
    if constexpr (kind != Kind::Kinematic) {
      const auto names = Words(Config(m, instance, "controls"));
      if (names.size() != (kind == Kind::Osc ? 7 : 1)) {
        throw std::runtime_error("wrong number of controls");
      }
      for (const auto& name : names) {
        int actuator = Actuator(m, instance, name);
        if (std::find(actuator_ids.begin(), actuator_ids.end(), actuator) != actuator_ids.end() ||
            m->actuator_gear[6 * m->actuator_outadr[actuator]] != 0) {
          throw std::runtime_error("controls must be distinct actuators with zero gear");
        }
        data->controls.push_back(m->actuator_ctrladr[actuator]);
        actuator_ids.push_back(actuator);
      }
    }
    for (int id = 0; id < m->nactuator; ++id) {
      if (m->actuator_plugin[id] == instance &&
          std::find(actuator_ids.begin(), actuator_ids.end(), id) == actuator_ids.end()) {
        throw std::runtime_error("instance has an actuator missing from outputs or controls");
      }
    }

    const auto n = data->joints.size();
    if constexpr (kind == Kind::Osc) {
      data->site = Id(m, mjOBJ_SITE, Config(m, instance, "site"));
      data->kp = Gain(m, instance, "kp", 150);
      data->damping = Gain(m, instance, "damping", 2);
      data->null_kp = Gain(m, instance, "null_kp", 10);
      data->limits = Numbers(m, instance, "limits", n);
      if (std::any_of(data->limits.begin(), data->limits.end(), [](mjtNum x) { return x <= 0; })) {
        throw std::runtime_error("torque limits must be positive");
      }
      const auto coupled = Config(m, instance, "coupled");
      if (!coupled.empty() && coupled != "true" && coupled != "false") {
        throw std::runtime_error("coupled must be true or false");
      }
      data->coupled = coupled == "true";
      for (const auto& name : names) {
        int joint = Id(m, mjOBJ_JOINT, name);
        int body = m->site_bodyid[data->site];
        while (body != 0 && body != m->jnt_bodyid[joint]) body = m->body_parentid[body];
        if (body == 0) throw std::runtime_error("OSC joints must be ancestors of the site");
      }
      data->factor.resize(n*n);
      data->jacobian.resize(6*n);
      data->inverse_jacobian.resize(6*n);
      data->site_jacobian.resize(6*m->nv);
      data->posture.resize(n);
    }
    if constexpr (kind == Kind::Gripper) {
      data->kp = Gain(m, instance, "kp", 1000);
      data->kv = Gain(m, instance, "kv", 0);
      data->force = Gain(m, instance, "force", 20);
      data->ranges = Numbers(m, instance, "ranges", 2*n);
    }
    if constexpr (kind == Kind::Kinematic) {
      data->kp = Gain(m, instance, "kp", 100);
      data->kv = Gain(m, instance, "kv", 20);
    }
    if constexpr (kind != Kind::Gripper) {
      data->mass.resize(n*n);
      data->basis.resize(m->nv);
      data->column.resize(m->nv);
      data->work.resize(n);
    }
    d->plugin_data[instance] = reinterpret_cast<uintptr_t>(data.release());
    return 0;
  } catch (const std::exception& error) {
    mju_warning("mujoco-world controller: %s", error.what());
    return -1;
  }
}

void Destroy(mjData* d, int instance) {
  delete Data(d, instance);
  d->plugin_data[instance] = 0;
}

int NoState(const mjModel*, int) { return 0; }
void NoReset(const mjModel*, mjtNum*, void*, int) {}

int OscState(const mjModel* m, int instance) {
  return static_cast<int>(Words(Config(m, instance, "joints")).size());
}

void ResetOsc(const mjModel* m, mjtNum* state, void* plugin_data, int) {
  auto& c = *static_cast<const Controller*>(plugin_data);
  for (std::size_t i = 0; i < c.joints.size(); ++i) state[i] = m->qpos0[c.joints[i].qpos];
}

void SelectedMass(const mjModel* m, const mjData* d, Controller& c) {
  const auto n = c.joints.size();
  for (std::size_t j = 0; j < n; ++j) {
    c.basis[c.joints[j].dof] = 1;
    mj_mulM(m, d, c.column.data(), c.basis.data());
    c.basis[c.joints[j].dof] = 0;
    for (std::size_t i = 0; i < n; ++i) c.mass[i*n+j] = c.column[c.joints[i].dof];
  }
}

// Symmetric pseudoinverse for a positive semidefinite task-space matrix.
// Jacobi rotations keep the eigenvectors orthogonal at rank-deficient poses.
void PseudoInverse(const mjtNum* matrix, int n, mjtNum* result) {
  std::array<mjtNum, 36> a{}, vectors{};
  std::copy_n(matrix, n*n, a.data());
  for (int i = 0; i < n; ++i) vectors[i*n+i] = 1;
  for (int sweep = 0; sweep < 32; ++sweep) {
    for (int p = 0; p < n; ++p) {
      for (int q = p+1; q < n; ++q) {
        mjtNum off = a[p*n+q];
        if (std::abs(off) <= 1e-15 * (std::abs(a[p*n+p]) + std::abs(a[q*n+q]))) continue;
        mjtNum angle = 0.5 * std::atan2(2*off, a[q*n+q] - a[p*n+p]);
        mjtNum cs = std::cos(angle), sn = std::sin(angle);
        for (int k = 0; k < n; ++k) {
          mjtNum x = a[k*n+p], y = a[k*n+q];
          a[k*n+p] = cs*x - sn*y; a[k*n+q] = sn*x + cs*y;
          x = vectors[k*n+p]; y = vectors[k*n+q];
          vectors[k*n+p] = cs*x - sn*y; vectors[k*n+q] = sn*x + cs*y;
        }
        for (int k = 0; k < n; ++k) {
          mjtNum x = a[p*n+k], y = a[q*n+k];
          a[p*n+k] = cs*x - sn*y; a[q*n+k] = sn*x + cs*y;
        }
      }
    }
  }
  mjtNum peak = 0;
  for (int i = 0; i < n; ++i) peak = std::max(peak, a[i*n+i]);
  std::fill_n(result, n*n, 0);
  for (int k = 0; k < n; ++k) {
    if (a[k*n+k] <= 1e-5*peak) continue;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) result[i*n+j] += vectors[i*n+k]*vectors[j*n+k]/a[k*n+k];
    }
  }
}

mjtNum Input(const mjData* d, int address, mjtNum fallback) {
  return std::isfinite(d->ctrl[address]) ? d->ctrl[address] : fallback;
}

void Osc(const mjModel* m, mjData* d, int instance, Controller& c) {
  const int n = static_cast<int>(c.joints.size());
  mjtNum* jac = c.site_jacobian.data();
  mj_jacSite(m, d, jac, jac + 3*m->nv, c.site);

  const mjtNum* position = d->site_xpos + 3*c.site;
  const mjtNum* orientation = d->site_xmat + 9*c.site;
  mjtNum desired[4];
  for (int i = 0; i < 4; ++i) desired[i] = Input(d, c.controls[3+i], 0);
  mjtNum target[9];
  if (mju_normalize4(desired) < mjMINVAL) {
    mju_copy(target, orientation, 9);
  } else {
    mju_quat2Mat(target, desired);
  }
  mjtNum error[6]{};
  for (int j = 0; j < 3; ++j) {
    error[j] = c.kp * (Input(d, c.controls[j], position[j]) - position[j]);
    mjtNum from[3] = {orientation[j], orientation[3+j], orientation[6+j]};
    mjtNum to[3] = {target[j], target[3+j], target[6+j]};
    mjtNum cross[3];
    mju_cross(cross, from, to);
    for (int i = 0; i < 3; ++i) error[3+i] += 0.5*c.kp*cross[i];
  }
  SelectedMass(m, d, c);
  std::copy(c.mass.begin(), c.mass.end(), c.factor.begin());
  if (mju_cholFactor(c.factor.data(), n, mjMINVAL) < n) {
    for (const auto& joint : c.joints) d->actuator_force[joint.output] = 0;
    return;
  }
  for (int row = 0; row < 6; ++row) {
    const mjtNum* jac_row = jac + row*m->nv;
    error[row] -= c.damping * std::sqrt(c.kp) * mju_dot(jac_row, d->qvel, m->nv);
    for (int j = 0; j < n; ++j) c.jacobian[row*n+j] = jac_row[c.joints[j].dof];
    mju_cholSolve(c.inverse_jacobian.data() + row*n, c.factor.data(), c.jacobian.data() + row*n, n);
  }
  mjtNum operational[36], inverse[36];
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      operational[i*6+j] = mju_dot(c.jacobian.data()+i*n, c.inverse_jacobian.data()+j*n, n);
    }
  }
  PseudoInverse(operational, 6, inverse);
  mjtNum wrench[6]{};
  if (c.coupled) {
    mju_mulMatVec(wrench, inverse, error, 6, 6);
  } else {
    for (int offset : {0, 3}) {
      mjtNum block[9], block_inverse[9];
      for (int i = 0; i < 3; ++i) std::copy_n(operational + (offset+i)*6+offset, 3, block + i*3);
      PseudoInverse(block, 3, block_inverse);
      mju_mulMatVec(wrench + offset, block_inverse, error + offset, 3, 3);
    }
  }

  const mjtNum* reference = d->plugin_state + m->plugin_stateadr[instance];
  for (int i = 0; i < n; ++i) {
    const auto& joint = c.joints[i];
    c.work[i] = c.null_kp*(reference[i] - d->qpos[joint.qpos])
        - 2*std::sqrt(c.null_kp)*d->qvel[joint.dof];
  }
  mju_mulMatVec(c.posture.data(), c.mass.data(), c.work.data(), n, n);
  mjtNum projected[6], correction[6];
  mju_mulMatVec(projected, c.inverse_jacobian.data(), c.posture.data(), 6, n);
  mju_mulMatVec(correction, inverse, projected, 6, 6);
  for (int i = 0; i < n; ++i) {
    const auto& joint = c.joints[i];
    mjtNum force = d->qfrc_bias[joint.dof] + c.posture[i];
    for (int row = 0; row < 6; ++row) force += c.jacobian[row*n+i]*(wrench[row] - correction[row]);
    d->actuator_force[joint.output] = std::clamp(force, -c.limits[i], c.limits[i]);
  }
}

void Gripper(mjData* d, Controller& c) {
  mjtNum fraction = (std::clamp(Input(d, c.controls[0], 0), mjtNum(-1), mjtNum(1)) + 1) / 2;
  for (std::size_t i = 0; i < c.joints.size(); ++i) {
    const auto& joint = c.joints[i];
    mjtNum target = c.ranges[2*i] + fraction * (c.ranges[2*i+1] - c.ranges[2*i]);
    mjtNum force = c.kp*(target - d->qpos[joint.qpos]) - c.kv*d->qvel[joint.dof];
    d->actuator_force[joint.output] = std::clamp(force, -c.force, c.force);
  }
}

void Kinematic(const mjModel* m, mjData* d, Controller& c) {
  const auto n = c.joints.size();
  SelectedMass(m, d, c);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& joint = c.joints[i];
    mjtNum position = d->qpos[joint.qpos];
    c.work[i] = c.kp * (Input(d, c.controls[i], position) - position) - c.kv*d->qvel[joint.dof];
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto& joint = c.joints[i];
    d->actuator_force[joint.output] = mju_dot(c.mass.data() + i*n, c.work.data(), n)
        + d->qfrc_bias[joint.dof] - d->qfrc_passive[joint.dof];
  }
}

template <Kind kind>
void Compute(const mjModel* m, mjData* d, int instance, int) {
  auto& controller = *Data(d, instance);
  if constexpr (kind == Kind::Osc) Osc(m, d, instance, controller);
  if constexpr (kind == Kind::Gripper) Gripper(d, controller);
  if constexpr (kind == Kind::Kinematic) Kinematic(m, d, controller);
}

template <Kind kind, std::size_t n>
void Register(const char* name, const char* const (&attributes)[n]) {
  mjpPlugin plugin;
  mjp_defaultPlugin(&plugin);
  plugin.name = name;
  plugin.nattribute = n;
  plugin.attributes = attributes;
  plugin.capabilityflags = mjPLUGIN_ACTUATOR;
  plugin.nstate = kind == Kind::Osc ? OscState : NoState;
  plugin.init = Init<kind>;
  plugin.destroy = Destroy;
  plugin.reset = kind == Kind::Osc ? ResetOsc : NoReset;
  plugin.compute = Compute<kind>;
  mjp_registerPlugin(&plugin);
}
}  // namespace

mjPLUGIN_LIB_INIT(mujoco_world) {
  Register<Kind::Osc>("mujoco_world.osc", kOsc);
  Register<Kind::Gripper>("mujoco_world.parallel_gripper", kGripper);
  Register<Kind::Kinematic>("mujoco_world.kinematic_position", kKinematic);
}
