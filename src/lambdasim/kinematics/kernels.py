# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-Ektro forward kinematics, batched DLS IK, and trajectory sampling kernels."""

from __future__ import annotations

import ektro as ek

_JOINT_HINGE = 1
_JOINT_SLIDE = 2
_JOINT_BALL = 3
_JOINT_FREE = 4
_PI = 3.141592653589793
_FD_EPS = 1.0e-4
_LINE_SEARCH_STEPS = 8
_INFINITY = float("inf")


@ek.func
def _fk_joint_motion(
    joint_kind: ek.int32,
    q_row: ek.array2d[ek.float32],
    batch_idx: ek.int32,
    q_start: ek.int32,
    q_ref: ek.float32,
    axis: ek.vec3,
) -> ek.mat44:
    if joint_kind == _JOINT_HINGE:
        angle = q_row[batch_idx, q_start] - q_ref
        rot = ek.math.quat_from_axis_angle(axis, angle)
        return ek.math.transform_to_matrix(ek.transform(ek.vec3(0.0), rot))
    if joint_kind == _JOINT_SLIDE:
        disp = axis * (q_row[batch_idx, q_start] - q_ref)
        return ek.math.transform_to_matrix(ek.transform(disp, ek.math.quat_identity()))
    if joint_kind == _JOINT_BALL:
        q = ek.quat(
            q_row[batch_idx, q_start + 0],
            q_row[batch_idx, q_start + 1],
            q_row[batch_idx, q_start + 2],
            q_row[batch_idx, q_start + 3],
        )
        return ek.math.transform_to_matrix(ek.transform(ek.vec3(0.0), ek.math.normalize(q)))
    if joint_kind == _JOINT_FREE:
        pos = ek.vec3(
            q_row[batch_idx, q_start + 0],
            q_row[batch_idx, q_start + 1],
            q_row[batch_idx, q_start + 2],
        )
        q = ek.quat(
            q_row[batch_idx, q_start + 3],
            q_row[batch_idx, q_start + 4],
            q_row[batch_idx, q_start + 5],
            q_row[batch_idx, q_start + 6],
        )
        return ek.math.transform_to_matrix(ek.transform(pos, ek.math.normalize(q)))
    return ek.math.transform_to_matrix(ek.math.transform_identity())


@ek.func
def _fk_joint_motion_variant(
    joint_kind: ek.int32,
    trial_q: ek.array3d[ek.float32],
    batch_idx: ek.int32,
    variant_idx: ek.int32,
    q_start: ek.int32,
    q_ref: ek.float32,
    axis: ek.vec3,
) -> ek.mat44:
    if joint_kind == _JOINT_HINGE:
        angle = trial_q[batch_idx, variant_idx, q_start] - q_ref
        rot = ek.math.quat_from_axis_angle(axis, angle)
        return ek.math.transform_to_matrix(ek.transform(ek.vec3(0.0), rot))
    if joint_kind == _JOINT_SLIDE:
        disp = axis * (trial_q[batch_idx, variant_idx, q_start] - q_ref)
        return ek.math.transform_to_matrix(ek.transform(disp, ek.math.quat_identity()))
    if joint_kind == _JOINT_BALL:
        q = ek.quat(
            trial_q[batch_idx, variant_idx, q_start + 0],
            trial_q[batch_idx, variant_idx, q_start + 1],
            trial_q[batch_idx, variant_idx, q_start + 2],
            trial_q[batch_idx, variant_idx, q_start + 3],
        )
        return ek.math.transform_to_matrix(ek.transform(ek.vec3(0.0), ek.math.normalize(q)))
    if joint_kind == _JOINT_FREE:
        pos = ek.vec3(
            trial_q[batch_idx, variant_idx, q_start + 0],
            trial_q[batch_idx, variant_idx, q_start + 1],
            trial_q[batch_idx, variant_idx, q_start + 2],
        )
        q = ek.quat(
            trial_q[batch_idx, variant_idx, q_start + 3],
            trial_q[batch_idx, variant_idx, q_start + 4],
            trial_q[batch_idx, variant_idx, q_start + 5],
            trial_q[batch_idx, variant_idx, q_start + 6],
        )
        return ek.math.transform_to_matrix(ek.transform(pos, ek.math.normalize(q)))
    return ek.math.transform_to_matrix(ek.math.transform_identity())


@ek.func
def _write_mat44_to_pose7(
    world: ek.mat44,
    body_q: ek.array3d[ek.float32],
    batch_idx: ek.int32,
    body_idx: ek.int32,
) -> None:
    rot = ek.mat33(
        world[0, 0],
        world[0, 1],
        world[0, 2],
        world[1, 0],
        world[1, 1],
        world[1, 2],
        world[2, 0],
        world[2, 1],
        world[2, 2],
    )
    q = ek.math.normalize(ek.math.quat_from_matrix(rot))
    body_q[batch_idx, body_idx, 0] = world[0, 3]
    body_q[batch_idx, body_idx, 1] = world[1, 3]
    body_q[batch_idx, body_idx, 2] = world[2, 3]
    body_q[batch_idx, body_idx, 3] = q[0]
    body_q[batch_idx, body_idx, 4] = q[1]
    body_q[batch_idx, body_idx, 5] = q[2]
    body_q[batch_idx, body_idx, 6] = q[3]


@ek.func
def _orthogonal_unit(
    axis: ek.vec3,
) -> ek.vec3:
    reference = ek.vec3(1.0, 0.0, 0.0)
    if ek.math.abs(axis[0]) > 0.9:
        reference = ek.vec3(0.0, 1.0, 0.0)
    return ek.math.normalize(ek.math.cross(axis, reference))


@ek.func
def _axis_angle_error(
    current: ek.vec3,
    target: ek.vec3,
) -> ek.vec3:
    c = ek.math.normalize(current)
    t = ek.math.normalize(target)
    cross = ek.math.cross(t, c)
    length = ek.math.length(cross)
    dot = ek.math.clamp(ek.math.dot(t, c), -1.0, 1.0)
    if length > 1.0e-8:
        return cross * (ek.math.atan2(length, dot) / length)
    if dot >= 0.0:
        return ek.vec3(0.0)
    return _orthogonal_unit(t) * ek.float32(_PI)


@ek.func
def _aligned_up_vector(
    current_direction: ek.vec3,
    target_direction: ek.vec3,
    current_up: ek.vec3,
) -> ek.vec3:
    current = ek.math.normalize(current_direction)
    target = ek.math.normalize(target_direction)
    cross = ek.math.cross(current, target)
    length = ek.math.length(cross)
    dot = ek.math.clamp(ek.math.dot(current, target), -1.0, 1.0)
    if length > 1.0e-8:
        rotation = ek.math.quat_from_axis_angle(cross / length, ek.math.atan2(length, dot))
        return ek.math.quat_rotate(rotation, current_up)
    if dot >= 0.0:
        return current_up
    rotation = ek.math.quat_from_axis_angle(_orthogonal_unit(current), ek.float32(_PI))
    return ek.math.quat_rotate(rotation, current_up)


@ek.func
def _cholesky_dot(
    system: ek.array3d[ek.float32],
    b: ek.int32,
    i: ek.int32,
    j: ek.int32,
) -> ek.float32:
    acc = ek.float32(0.0)
    for k in range(j):
        acc = acc + system[b, i, k] * system[b, j, k]
    return acc


@ek.func
def _cholesky_solve_batch(
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    count = data.active_dofs.shape[0]
    for i in range(count):
        for j in range(i + 1):
            value = data.system[b, i, j] - _cholesky_dot(data.system, b, i, j)
            if not ek.math.isfinite(value):
                return 0
            if i == j and value <= 0.0:
                return 0
            if i == j:
                data.system[b, i, j] = ek.math.sqrt(value)
            else:
                data.system[b, i, j] = value / data.system[b, j, j]
    for i in range(count):
        value = data.rhs[b, i]
        for j in range(i):
            value = value - data.system[b, i, j] * data.rhs[b, j]
        data.rhs[b, i] = value / data.system[b, i, i]
    for reverse in range(count):
        i = count - 1 - reverse
        value = data.rhs[b, i]
        for j in range(i + 1, count):
            value = value - data.system[b, j, i] * data.rhs[b, j]
        value = value / data.system[b, i, i]
        if not ek.math.isfinite(value):
            return 0
        data.rhs[b, i] = value
    return 1


@ek.func
def _assemble_active_system(
    data: IKBatchData,
    b: ek.int32,
) -> None:
    count = data.active_dofs.shape[0]
    for i in range(count):
        rhs = -data.g[b, i]
        free_i = data.free_mask[b, i]
        for j in range(count):
            free_j = data.free_mask[b, j]
            rhs = rhs - data.H[b, i, j] * data.step[b, j] * ek.float32(1 - free_j)
            data.system[b, i, j] = data.H[b, i, j] * ek.float32(free_i * free_j)
        data.system[b, i, i] = data.system[b, i, i] + ek.float32(1 - free_i)
        data.rhs[b, i] = rhs * ek.float32(free_i)


@ek.func
def _select_most_violated(
    model: KinematicModelData,
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    count = data.active_dofs.shape[0]
    selected = ek.int32(-1)
    largest = ek.float32(0.0)
    bound = ek.float32(0.0)
    for i in range(count):
        if data.free_mask[b, i] == 0:
            continue
        value = data.rhs[b, i]
        data.step[b, i] = value
        d = data.active_dofs[i]
        lo = model.q_lower[d] - data.joint_q[b, d]
        hi = model.q_upper[d] - data.joint_q[b, d]
        violation = ek.math.max(lo - value, value - hi)
        if violation > largest:
            selected = i
            largest = violation
            bound = ek.math.clamp(value, lo, hi)
    if selected != -1:
        data.step[b, selected] = bound
        data.free_mask[b, selected] = 0
    return selected


@ek.func
def _box_projected_step(
    model: KinematicModelData,
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    count = data.active_dofs.shape[0]
    for i in range(count):
        data.free_mask[b, i] = 1
    if data.use_joint_limits == 0:
        _assemble_active_system(data, b)
        if _cholesky_solve_batch(data, b) == 0:
            return 0
        for i in range(count):
            data.step[b, i] = data.rhs[b, i]
        return 1
    for _ in range(count + 1):
        _assemble_active_system(data, b)
        if _cholesky_solve_batch(data, b) == 0:
            return 0
        if _select_most_violated(model, data, b) == -1:
            return 1
    return 1


@ek.func
def _is_converged(
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    if data.position_weight > 0.0 and data.metrics[b, 0, 0] >= data.position_tol:
        return 0
    if data.rotation_weight > 0.0:
        if data.metrics[b, 0, 1] >= data.rotation_tol or data.metrics[b, 0, 2] >= data.rotation_tol:
            return 0
    return 1


@ek.func
def _normal_system_finite(
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    count = data.active_dofs.shape[0]
    for i in range(count):
        if not ek.math.isfinite(data.g[b, i]):
            return 0
        for j in range(count):
            if not ek.math.isfinite(data.H[b, i, j]):
                return 0
    return 1


@ek.func
def _write_line_search_trials(
    model: KinematicModelData,
    data: IKBatchData,
    b: ek.int32,
) -> None:
    nq = data.joint_q.shape[1]
    active_count = data.active_dofs.shape[0]
    for s in range(_LINE_SEARCH_STEPS):
        v = s + 1
        scale = ek.math.pow(ek.float32(0.5), ek.float32(s))
        for d in range(nq):
            data.trial_q[b, v, d] = data.joint_q[b, d]
        for a in range(active_count):
            d = data.active_dofs[a]
            candidate = data.joint_q[b, d] + data.step[b, a] * scale
            if data.use_joint_limits != 0:
                candidate = ek.math.clamp(candidate, model.q_lower[d], model.q_upper[d])
            data.trial_q[b, v, d] = candidate


@ek.func
def _jacobian_col_dot(
    data: IKBatchData,
    b: ek.int32,
    i: ek.int32,
    j: ek.int32,
) -> ek.float32:
    acc = ek.float32(0.0)
    res_count = data.residual.shape[2]
    for r in range(res_count):
        acc = acc + data.jacobian[b, r, i] * data.jacobian[b, r, j]
    return acc


@ek.func
def _line_search_finite(
    data: IKBatchData,
    b: ek.int32,
) -> ek.int32:
    for v in range(_LINE_SEARCH_STEPS + 1):
        if not ek.math.isfinite(data.objective[b, v]):
            return 0
        for c in range(3):
            if not ek.math.isfinite(data.metrics[b, v, c]):
                return 0
    return 1


@ek.kernel
def fk_batch_kernel(
    model_data: KinematicModelData,
    qpos: ek.array2d[ek.float32],
    env_mask: ek.array[ek.int32],
    body_world: ek.array2d[ek.mat44],
    body_q: ek.array3d[ek.float32],
) -> None:
    b = ek.tid()
    if env_mask[b] == 0:
        return
    body_count = model_data.body_parent.shape[0]
    for i in range(body_count):
        parent = model_data.body_parent[i]
        kind = model_data.body_joint_kind[i]
        parent_world = ek.math.transform_to_matrix(ek.math.transform_identity())
        if parent >= 0:
            parent_world = body_world[b, parent]
        motion = _fk_joint_motion(
            kind,
            qpos,
            b,
            model_data.body_q_start[i],
            model_data.body_q_ref[i],
            model_data.body_joint_axis[i],
        )
        if kind == _JOINT_FREE:
            world = parent_world @ motion
        else:
            world = parent_world @ model_data.body_X_p[i] @ motion @ model_data.body_X_c_inv[i]
        body_world[b, i] = world
        _write_mat44_to_pose7(world, body_q, b, i)


@ek.kernel
def ee_world_xform_kernel(
    body_world: ek.array2d[ek.mat44],
    ee_body: ek.array[ek.int32],
    ee_local: ek.array[ek.mat44],
    ee_world: ek.array2d[ek.mat44],
) -> None:
    b, e = ek.tid()
    ee_world[b, e] = body_world[b, ee_body[e]] @ ee_local[e]


@ek.kernel
def kinematic_reset_rows_kernel(
    initial_qpos: ek.array[ek.float32],
    env_mask: ek.array[ek.int32],
    qpos: ek.array2d[ek.float32],
) -> None:
    b, d = ek.tid()
    if env_mask[b] == 0:
        return
    qpos[b, d] = initial_qpos[d]


@ek.kernel
def kinematic_zero_rows_kernel(
    env_mask: ek.array[ek.int32],
    qvel: ek.array2d[ek.float32],
) -> None:
    b, d = ek.tid()
    if env_mask[b] == 0:
        return
    qvel[b, d] = ek.float32(0.0)


@ek.kernel
def joint_traj_sample_kernel(
    knots: ek.array3d[ek.float32],
    seg: ek.int32,
    weight: ek.float32,
    out: ek.array2d[ek.float32],
) -> None:
    b, d = ek.tid()
    left = knots[b, seg, d]
    right = knots[b, seg + 1, d]
    out[b, d] = left + (right - left) * weight


@ek.kernel
def ik_init_kernel(
    model: KinematicModelData,
    data: IKBatchData,
) -> None:
    b = ek.tid()
    nq = data.joint_q.shape[1]
    for d in range(nq):
        data.joint_q[b, d] = data.q_initial[b, d]
    if data.use_joint_limits != 0:
        active_count = data.active_dofs.shape[0]
        for a in range(active_count):
            d = data.active_dofs[a]
            data.joint_q[b, d] = ek.math.clamp(data.joint_q[b, d], model.q_lower[d], model.q_upper[d])
    data.status[b] = 0


@ek.kernel
def ik_prepare_variants_kernel(
    data: IKBatchData,
) -> None:
    b, v = ek.tid()
    if v > 0 and data.status[b] != 0:
        return
    nq = data.joint_q.shape[1]
    for d in range(nq):
        data.trial_q[b, v, d] = data.joint_q[b, d]
    if v > 0:
        d = data.active_dofs[v - 1]
        data.trial_q[b, v, d] = data.trial_q[b, v, d] + ek.float32(_FD_EPS)


@ek.kernel
def ik_fk_variants_kernel(
    model: KinematicModelData,
    data: IKBatchData,
) -> None:
    b, v = ek.tid()
    if v > 0 and data.status[b] != 0:
        return
    body_count = model.body_parent.shape[0]
    for i in range(body_count):
        parent = model.body_parent[i]
        kind = model.body_joint_kind[i]
        parent_world = ek.math.transform_to_matrix(ek.math.transform_identity())
        if parent >= 0:
            parent_world = data.body_world[b, v, parent]
        motion = _fk_joint_motion_variant(
            kind,
            data.trial_q,
            b,
            v,
            model.body_q_start[i],
            model.body_q_ref[i],
            model.body_joint_axis[i],
        )
        if kind == _JOINT_FREE:
            world = parent_world @ motion
        else:
            world = parent_world @ model.body_X_p[i] @ motion @ model.body_X_c_inv[i]
        data.body_world[b, v, i] = world


@ek.kernel
def ik_residual_kernel(
    data: IKBatchData,
) -> None:
    b, v = ek.tid()
    if v > 0 and data.status[b] != 0:
        return
    position_max = ek.float32(0.0)
    direction_max = ek.float32(0.0)
    up_max = ek.float32(0.0)
    objective = ek.float64(0.0)
    ee_count = data.ee_body.shape[0]
    for e in range(ee_count):
        world = data.body_world[b, v, data.ee_body[e]] @ data.ee_local[e]
        position = ek.vec3(world[0, 3], world[1, 3], world[2, 3])
        direction = ek.math.transform_vector(world, data.local_direction[e])
        up = ek.math.transform_vector(world, data.local_up[e])
        position_error = position - data.target_position[b, e]
        direction_error = _axis_angle_error(direction, data.target_direction[b, e])
        aligned_up = _aligned_up_vector(direction, data.target_direction[b, e], up)
        up_error = _axis_angle_error(aligned_up, data.target_up[b, e])
        pos_len = ek.math.length(position_error)
        dir_len = ek.math.length(direction_error)
        up_len = ek.math.length(up_error)
        position_max = ek.math.max(position_max, pos_len)
        direction_max = ek.math.max(direction_max, dir_len)
        up_max = ek.math.max(up_max, up_len)
        if (
            not ek.math.isfinite(pos_len)
            or not ek.math.isfinite(dir_len)
            or not ek.math.isfinite(up_len)
        ):
            position_max = ek.float32(_INFINITY)
        for c in range(3):
            pe = position_error[c] * data.position_weight
            de = direction_error[c] * data.rotation_weight
            ue = up_error[c] * data.rotation_weight
            data.residual[b, v, e * 9 + c] = pe
            data.residual[b, v, e * 9 + 3 + c] = de
            data.residual[b, v, e * 9 + 6 + c] = ue
            objective = objective + ek.float64(pe) * ek.float64(pe)
            objective = objective + ek.float64(de) * ek.float64(de)
            objective = objective + ek.float64(ue) * ek.float64(ue)
    if not ek.math.isfinite(objective):
        position_max = ek.float32(_INFINITY)
    data.metrics[b, v, 0] = position_max
    data.metrics[b, v, 1] = direction_max
    data.metrics[b, v, 2] = up_max
    data.objective[b, v] = objective


@ek.kernel
def ik_jacobian_kernel(
    data: IKBatchData,
) -> None:
    b, r, a = ek.tid()
    if data.status[b] != 0:
        return
    data.jacobian[b, r, a] = (data.residual[b, a + 1, r] - data.residual[b, 0, r]) / ek.float32(_FD_EPS)


@ek.kernel
def ik_normal_system_kernel(
    data: IKBatchData,
) -> None:
    b, i = ek.tid()
    if data.status[b] != 0:
        return
    grad = ek.float32(0.0)
    res_count = data.residual.shape[2]
    for r in range(res_count):
        grad = grad + data.jacobian[b, r, i] * data.residual[b, 0, r]
    data.g[b, i] = grad
    active_count = data.active_dofs.shape[0]
    for j in range(active_count):
        hessian = _jacobian_col_dot(data, b, i, j)
        if i == j:
            hessian = hessian + data.damping
        data.H[b, i, j] = hessian


@ek.kernel
def ik_bounded_step_kernel(
    model: KinematicModelData,
    data: IKBatchData,
) -> None:
    b = ek.tid()
    active_count = data.active_dofs.shape[0]
    for a in range(active_count):
        data.step[b, a] = ek.float32(0.0)
    if data.status[b] != 0:
        return
    for c in range(3):
        if not ek.math.isfinite(data.metrics[b, 0, c]):
            data.status[b] = 3
            return
    if _is_converged(data, b) == 1:
        data.status[b] = 1
        return
    if _normal_system_finite(data, b) == 0:
        data.status[b] = 3
        return
    if _box_projected_step(model, data, b) == 0:
        data.status[b] = 3
        return
    norm_sq = ek.float32(0.0)
    for a in range(active_count):
        norm_sq = norm_sq + data.step[b, a] * data.step[b, a]
    norm = ek.math.sqrt(norm_sq)
    if not ek.math.isfinite(norm):
        data.status[b] = 3
        return
    if norm < 1.0e-6:
        data.status[b] = 2
        return
    if norm > data.max_step_norm:
        scale = data.max_step_norm / norm
        for a in range(active_count):
            data.step[b, a] = data.step[b, a] * scale
    _write_line_search_trials(model, data, b)


@ek.kernel
def ik_accept_kernel(
    data: IKBatchData,
) -> None:
    b = ek.tid()
    if data.status[b] != 0:
        return
    if _line_search_finite(data, b) == 0:
        data.status[b] = 3
        return
    base_pos = data.metrics[b, 0, 0]
    nq = data.joint_q.shape[1]
    for v in range(1, _LINE_SEARCH_STEPS + 1):
        pos_ok = data.metrics[b, v, 0] < base_pos
        if base_pos <= data.max_position_error:
            pos_ok = data.metrics[b, v, 0] <= data.max_position_error
        if not pos_ok or data.objective[b, v] >= data.objective[b, 0] - ek.float64(1.0e-9):
            continue
        for d in range(nq):
            data.joint_q[b, d] = data.trial_q[b, v, d]
        return
    data.status[b] = 2


@ek.kernel
def ik_finalize_kernel(
    model: KinematicModelData,
    data: IKBatchData,
) -> None:
    b = ek.tid()
    data.success[b] = 0
    data.cost[b] = data.objective[b, 0]
    data.pos_err[b] = data.metrics[b, 0, 0]
    data.rot_err[b] = ek.math.max(data.metrics[b, 0, 1], data.metrics[b, 0, 2])
    act_count = model.actuated_q_col.shape[0]
    for u in range(act_count):
        data.actuated_q[b, u] = data.joint_q[b, model.actuated_q_col[u]]
    nq = data.joint_q.shape[1]
    for d in range(nq):
        if not ek.math.isfinite(data.joint_q[b, d]):
            data.status[b] = 3
    for c in range(3):
        if not ek.math.isfinite(data.metrics[b, 0, c]):
            data.status[b] = 3
    if not ek.math.isfinite(data.objective[b, 0]):
        data.status[b] = 3
    if data.status[b] == 3:
        data.cost[b] = ek.float64(_INFINITY)
        return
    if _is_converged(data, b) == 1:
        data.success[b] = 1


@ek.cls(native=True)
class KinematicModelData:
    """Read-only device-resident rigid tree constants shared by FK and IK kernels."""

    body_parent: ek.array[ek.int32]
    body_joint_kind: ek.array[ek.int32]
    body_q_start: ek.array[ek.int32]
    body_q_ref: ek.array[ek.float32]
    body_joint_axis: ek.array[ek.vec3]
    body_X_p: ek.array[ek.mat44]
    body_X_c_inv: ek.array[ek.mat44]
    q_lower: ek.array[ek.float32]
    q_upper: ek.array[ek.float32]
    actuated_q_col: ek.array[ek.int32]


@ek.cls(native=True)
class IKBatchData:
    """Mutable batched IK workspace arrays and solver hyperparameters on device."""

    q_initial: ek.array2d[ek.float32]
    active_dofs: ek.array[ek.int32]
    ee_body: ek.array[ek.int32]
    ee_local: ek.array[ek.mat44]
    local_direction: ek.array[ek.vec3]
    local_up: ek.array[ek.vec3]
    target_position: ek.array2d[ek.vec3]
    target_direction: ek.array2d[ek.vec3]
    target_up: ek.array2d[ek.vec3]
    joint_q: ek.array2d[ek.float32]
    actuated_q: ek.array2d[ek.float32]
    status: ek.array[ek.int32]
    trial_q: ek.array3d[ek.float32]
    body_world: ek.array3d[ek.mat44]
    residual: ek.array3d[ek.float32]
    metrics: ek.array3d[ek.float32]
    objective: ek.array2d[ek.float64]
    jacobian: ek.array3d[ek.float32]
    H: ek.array3d[ek.float32]
    system: ek.array3d[ek.float32]
    g: ek.array2d[ek.float32]
    rhs: ek.array2d[ek.float32]
    step: ek.array2d[ek.float32]
    free_mask: ek.array2d[ek.int32]
    success: ek.array[ek.int32]
    cost: ek.array[ek.float64]
    pos_err: ek.array[ek.float32]
    rot_err: ek.array[ek.float32]
    use_joint_limits: ek.int32
    position_tol: ek.float32
    rotation_tol: ek.float32
    position_weight: ek.float32
    rotation_weight: ek.float32
    damping: ek.float32
    max_position_error: ek.float32
    max_step_norm: ek.float32


__all__ = [
    "IKBatchData",
    "KinematicModelData",
    "ee_world_xform_kernel",
    "fk_batch_kernel",
    "ik_accept_kernel",
    "ik_bounded_step_kernel",
    "ik_finalize_kernel",
    "ik_fk_variants_kernel",
    "ik_init_kernel",
    "ik_jacobian_kernel",
    "ik_normal_system_kernel",
    "ik_prepare_variants_kernel",
    "ik_residual_kernel",
    "joint_traj_sample_kernel",
    "kinematic_reset_rows_kernel",
    "kinematic_zero_rows_kernel",
]
