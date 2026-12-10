"""Geometry queries used by the TSX task evaluator."""

import mujoco
import numpy as np


def qmul(a, b):
    return np.r_[a[0] * b[0] - np.dot(a[1:], b[1:]),
                 a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def rotate(q, vector):
    return vector + 2 * np.cross(q[1:], np.cross(q[1:], vector) + q[0] * vector)


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _area(points):
    if not len(points):
        return 0.0
    return abs(sum(_cross2(a, b) for a, b in zip(points, np.roll(points, -1, axis=0)))) / 2


def _clip(subject, triangle):
    direction = np.sign(_cross2(triangle[1] - triangle[0], triangle[2] - triangle[0]))
    for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
        if not len(subject):
            break
        result = []
        for a, b in zip(np.roll(subject, 1, axis=0), subject):
            da = direction * _cross2(end - start, a - start)
            db = direction * _cross2(end - start, b - start)
            if (da < 0) != (db < 0):
                result.append(a + (b - a) * da / (da - db))
            if db >= 0:
                result.append(b)
        subject = np.asarray(result)
    return subject


def coverage(goal, pose, goal_triangles, block_triangles):
    def transform(frame, triangles):
        c, s = np.cos(frame[2]), np.sin(frame[2])
        return np.asarray(triangles) @ np.array([[c, s], [-s, c]]) + frame[:2]

    target = transform(goal, goal_triangles)
    block = transform(pose, block_triangles)
    overlap = sum(_area(_clip(a, b)) for a in target for b in block)
    return np.clip(overlap / sum(map(_area, target)), 0, 1)


def _surface(model, geom, cache):
    if geom in cache:
        return cache[geom]
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        points = []
        for axis in range(3):
            others = [i for i in range(3) if i != axis]
            line = np.linspace(-size[axis], size[axis], max(2, int(np.ceil(size[axis] / 0.001)) + 1))
            for y in (-1, 1):
                for z in (-1, 1):
                    edge = np.empty((len(line), 3))
                    edge[:, axis] = line
                    edge[:, others] = size[others] * [y, z]
                    points.extend(edge)
    else:
        radius, half = size[:2]
        angles = np.linspace(0, 2 * np.pi, max(32, int(np.ceil(2 * np.pi * max(size) / .002))), endpoint=False)
        circle = np.array([np.cos(angles), np.sin(angles)]).T
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            rings = [(radius, radius, z) for z in (-half, half)]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            rings = [(radius, radius, z) for z in np.linspace(-half, half, max(2, int(np.ceil(half / .001)) + 1))]
            rings.extend((radius * np.cos(a), radius * np.cos(a), sign * (half + radius * np.sin(a)))
                         for sign in (-1, 1) for a in np.linspace(0, np.pi / 2, 9)[1:])
        elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            rx, ry, rz = (radius,) * 3 if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size
            rings = [(rx * np.cos(a), ry * np.cos(a), rz * np.sin(a))
                     for a in np.linspace(-np.pi / 2, np.pi / 2, max(17, int(np.ceil(np.pi * rz / .002)) + 1))]
        else:
            raise ValueError(f"Unsupported task surface geometry type {kind}")
        points = np.concatenate([np.c_[circle * [rx, ry], np.full(len(circle), z)] for rx, ry, z in rings])
    cache[geom] = np.asarray(points)
    return cache[geom]


def sampled_contact(model, data, a, b, slack, cache):
    box = mujoco.mjtGeom.mjGEOM_BOX
    for first in a:
        for second in b:
            tol = max(model.geom_margin[first], model.geom_margin[second]) + slack
            for src, dst in ((first, second), (second, first)):
                if model.geom_type[dst] != box:
                    continue
                world = _surface(model, src, cache) @ data.geom_xmat[src].reshape(3, 3).T + data.geom_xpos[src]
                local = (world - data.geom_xpos[dst]) @ data.geom_xmat[dst].reshape(3, 3)
                q = np.abs(local) - model.geom_size[dst]
                distance = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)
                if np.any(distance < tol):
                    return True
    return False


def bottom(model, body, quat, cache):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lowest = np.inf
    for geom, owner in enumerate(model.geom_bodyid):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        while owner and owner != body:
            owner = model.body_parentid[owner]
        if owner != body:
            continue
        points = _surface(model, geom, cache) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (points - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        lowest = min(lowest, np.min(rotate(np.asarray(quat), local)[:, 2]))
    if not np.isfinite(lowest):
        raise ValueError("Task bottom query requires collision geometry")
    return -lowest
