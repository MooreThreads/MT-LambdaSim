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

"""Compile one native rigid batch; authored assets remain independent in CPU space."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, get_type_hints

import ektro as ek
import mujoco
import numpy as np

from lambdasim.assets.rigid.description import RigidEntityDesc
from lambdasim.assets.rigid.selection import select_rigid_description
from lambdasim.solvers.mujoco.compiler import _build_mujoco_spec
from lambdasim.solvers.mujoco.options import MujocoBuildConfig, MujocoPhysicsOptions


@dataclass
class VariantModels:
    """Finalize-only staging. The carrier owns the common slots and mesh bank.

    Each original MuJoCo model contains only its authored colliders. ``slots``
    maps its geom IDs to carrier IDs; ``mesh_ids`` maps local to pooled mesh IDs.
    No padded contact is ever used to compute a row's mass or inertia.
    """

    carrier: mujoco.MjModel
    """Compiled model containing the common topology and padded collider slots."""
    originals: tuple[mujoco.MjModel, ...]
    """Original host MuJoCo model for each world row."""
    slots: tuple[np.ndarray, ...]
    """Collider-slot correspondence used to stack per-world geom data."""
    mesh_ids: tuple[np.ndarray, ...]
    """Mesh identifiers in the common asset bank."""

    extension_ids: tuple[int, ...] = ()
    """Optional variant extension indices associated with each world row."""

    def collision_mask(self) -> np.ndarray | None:
        """Build one bit per slot and row, or use the backend's all-active broadcast."""
        if all(len(slots) == self.carrier.ngeom for slots in self.slots):
            return None
        active = np.zeros((len(self.slots), self.carrier.ngeom), dtype=bool)
        active[:, self.extension_ids] = True
        for row, slots in enumerate(self.slots):
            active[row, slots] = True
        return active

    def initialize_geom_poses(self, data, carrier_data: mujoco.MjData) -> None:
        """Seed each row's fixed geoms once. Native FK updates only moving geoms."""
        positions = np.tile(carrier_data.geom_xpos, (len(self.slots), 1, 1))
        rotations = np.tile(carrier_data.geom_xmat, (len(self.slots), 1, 1))
        placements = {}
        for row, (model, slots) in enumerate(zip(self.originals, self.slots)):
            if id(model) not in placements:
                initial = mujoco.MjData(model)
                mujoco.mj_kinematics(model, initial)
                placements[id(model)] = initial.geom_xpos.copy(), initial.geom_xmat.copy()
            positions[row, slots], rotations[row, slots] = placements[id(model)]
        data.geom_xpos.assign(positions)
        data.geom_xmat.assign(rotations.reshape((*rotations.shape[:2], 3, 3)))


def _compatible_actuator_recipes(
    actuators: tuple[Any, ...],
    base_actuators: tuple[Any, ...],
) -> bool:
    if len(actuators) != len(base_actuators):
        return False
    for act, base in zip(actuators, base_actuators):
        if (
            (act.path != base.path and {act.path, base.path} not in (
                {act.joint_path + "/drive", act.joint_path + ".__drive_angular"},
                {act.joint_path + "/drive", act.joint_path + ".__drive_linear"},
            ))
            or act.joint_path != base.joint_path
            or act.mode != base.mode
            or (act.target_position or (0.0,)) != (base.target_position or (0.0,))
            or (act.target_velocity or (0.0,)) != (base.target_velocity or (0.0,))
            or bool(act.effort_limit) != bool(base.effort_limit)
            or (act.control_range is None) != (base.control_range is None)
            or (act.force_range is None) != (base.force_range is None)
        ):
            return False
    return True


def compile_variant_models(
    descriptions: tuple[RigidEntityDesc, ...],
    selection,
    physics_options: MujocoPhysicsOptions,
    build_config: MujocoBuildConfig,
    *,
    extension=None,
) -> VariantModels:
    """Compile each distinct asset composition once, plus one common slot model."""
    base = descriptions[0]
    base_bodies = [body.path for body in base.bodies]
    base_body_ids = {path: idx for idx, path in enumerate(base_bodies)}
    base_parent_ids = [
        -1 if body.parent_path is None else base_body_ids[body.parent_path] for body in base.bodies
    ]
    base_has_children = [False] * len(base.bodies)
    for pid in base_parent_ids:
        if pid >= 0:
            base_has_children[pid] = True
    if selection != select_rigid_description(base):
        raise ValueError("Mixed descriptions must already be selected at the entity mount")
    mesh_bank, slot_geoms, compiled = {}, {}, {}
    collidable_meshes: set[str] = set()
    rows = []
    for row, desc in enumerate(descriptions):
        if id(desc) not in compiled:
            body_ids = {body.path: idx for idx, body in enumerate(desc.bodies)}
            if len(body_ids) != len(base_bodies) or desc.scene != base.scene:
                raise ValueError(f"ENV {row}: incompatible body count or scene settings")
            desc_parent_ids = [
                -1 if body.parent_path is None else body_ids[body.parent_path] for body in desc.bodies
            ]
            desc_has_children = [False] * len(desc.bodies)
            for pid in desc_parent_ids:
                if pid >= 0:
                    desc_has_children[pid] = True
            # Multi-body trees require matching ordered body paths; standalone single-body
            # root entities (no parent, no children) have unambiguous slot identity even when
            # variants come from differently named USD prims (e.g. bottle_13 vs bottle_4).
            for idx, (b_desc, b_base) in enumerate(zip(desc.bodies, base.bodies)):
                if desc_parent_ids[idx] != base_parent_ids[idx]:
                    raise ValueError(f"ENV {row}: multi-body variants require matching ordered body paths")
                if b_desc.path != b_base.path:
                    standalone_root = (
                        desc_parent_ids[idx] < 0
                        and base_parent_ids[idx] < 0
                        and not desc_has_children[idx]
                        and not base_has_children[idx]
                    )
                    if not standalone_root:
                        raise ValueError(f"ENV {row}: multi-body variants require matching ordered body paths")
            # Control channels and graph-side limits are shared. Reject differing
            # recipes rather than applying the first actuator's targets to all rows.
            if not _compatible_actuator_recipes(desc.actuators, base.actuators) or tuple(
                j.velocity_limit for j in desc.joints
            ) != tuple(j.velocity_limit for j in base.joints):
                raise ValueError(f"ENV {row}: incompatible actuator binding or joint velocity limit")
            if build_config.mocap_body_paths and desc.bodies != base.bodies:
                raise NotImplementedError("Mixed mocap target initialization requires row-specific bindings")
            if len(desc.joints) != len(base.joints):
                raise ValueError(f"ENV {row}: incompatible joint identities or types")
            for j_desc, j_base in zip(desc.joints, base.joints):
                if j_desc.joint_type != j_base.joint_type:
                    raise ValueError(f"ENV {row}: incompatible joint identities or types")
                if j_desc.path != j_base.path:
                    j_desc_owner = body_ids.get(j_desc.child_body_path, -1)
                    j_base_owner = base_body_ids.get(j_base.child_body_path, -1)
                    if not (
                        j_desc.joint_type == "free"
                        and j_desc_owner >= 0
                        and j_desc_owner == j_base_owner
                    ):
                        raise ValueError(f"ENV {row}: incompatible joint identities or types")
            local_selection = select_rigid_description(desc)
            host = _build_mujoco_spec(desc, local_selection, physics_options, build_config).compile()
            local_slot_keys = [None] * host.ngeom
            mesh_keys = [None] * host.nmesh
            counts = Counter()
            for geom in desc.geoms:
                owner = body_ids[geom.body_path] if geom.body_path else -1
                kind = (owner, geom.geom_type, geom.collision_group, geom.collision_enabled, geom.condim)
                key = (*kind, counts[kind])
                counts[kind] += 1
                gid = host.geom(geom.path).id
                local_slot_keys[gid] = key
                if key not in slot_geoms:
                    slot_geoms[key] = replace(
                        geom, path=f"/__slot_{len(slot_geoms)}", body_path=base_bodies[owner] if owner >= 0 else None
                    )
                if geom.geom_type == "mesh":
                    mesh_key = geom.mesh_vertices, geom.mesh_faces
                    if mesh_key not in mesh_bank:
                        mesh_bank[mesh_key] = (f"pool_mesh_{len(mesh_bank)}", geom)
                    mesh_name = mesh_bank[mesh_key][0]
                    mesh_keys[host.geom_dataid[gid]] = mesh_name
                    if host.geom_contype[gid] or host.geom_conaffinity[gid]:
                        collidable_meshes.add(mesh_name)
            compiled[id(desc)] = host, local_slot_keys, mesh_keys
        rows.append(compiled[id(desc)])

    carrier_desc = replace(base, geoms=tuple(slot_geoms.values()))
    carrier_spec = _build_mujoco_spec(
        carrier_desc,
        select_rigid_description(carrier_desc),
        physics_options,
        build_config,
        mesh_bank,
    )
    if extension is not None:
        # Shared attachments must resolve to the same padded slot in every row.
        aliases = None
        for host, keys, _ in compiled.values():
            mapping = {host.geom(i).name: slot_geoms[key].path for i, key in enumerate(keys)}
            if aliases is None:
                aliases = mapping
            else:
                aliases = {key: val for key, val in aliases.items() if mapping.get(key) == val}
        extension.edit_spec(carrier_spec, aliases)
    # A pooled mesh needs a hull if any row can collide with it. A reference from
    # a disabled carrier geom does not make MuJoCo build that hull.
    used = {geom.meshname for geom in carrier_spec.geoms if geom.contype or geom.conaffinity}
    refs = [
        carrier_spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name)
        for name, _ in mesh_bank.values()
        if name in collidable_meshes and name not in used
    ]
    if refs:
        carrier_spec.compile()
        for ref in refs:
            carrier_spec.delete(ref)
    carrier = carrier_spec.compile()
    missing_hulls = [name for name in collidable_meshes if carrier.mesh_graphadr[carrier.mesh(name).id] < 0]
    if missing_hulls:
        raise ValueError("Mixed rigid carrier contains a collision mesh without a compiled convex hull")
    slot_ids = {key: carrier.geom(geom.path).id for key, geom in slot_geoms.items()}
    extras = tuple(sorted(set(range(carrier.ngeom)).difference(slot_ids.values())))
    return VariantModels(
        carrier,
        tuple(row[0] for row in rows),
        tuple(np.array([slot_ids[key] for key in keys], dtype=np.int32) for _, keys, _ in rows),
        tuple(np.array([carrier.mesh(key).id for key in keys], dtype=np.int32) for _, _, keys in rows),
        extras,
    )


def bind_variant_rows(device_model, models: VariantModels, device: str) -> None:
    """Upload differing model fields once, before preparing native collision or graph workspaces."""
    carrier = models.carrier
    # Native preparation consults this host-side flag to schedule damping work.
    if any(np.any(m.dof_damping) or np.any(getattr(m, "dof_dampingpoly", ())) for m in models.originals):
        meta_attr = (
            "_static_model_metadata" if hasattr(device_model, "_static_model_metadata") else "_runtime_static_plan"
        )
        setattr(device_model, meta_attr, replace(getattr(device_model, meta_attr), has_dof_damping=True))
    device_model.stat.meaninertia = ek.array(
        [m.stat.meaninertia for m in models.originals], dtype=ek.float32, device=device
    )

    for name, spec in get_type_hints(type(device_model)).items():
        if not hasattr(spec, "shape") or not hasattr(carrier, name):
            continue
        # These addresses refer to the common slot table / pooled mesh payload.
        if name.startswith(("mesh_", "oct_")) or name in ("body_geomnum", "body_geomadr"):
            continue
        if name == "dof_length" and not any(
            m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP) for m in models.originals
        ):
            continue  # Length is consumed only by the native sleeping kernels.
        # Shared extension pairs/plugins exist only in the finalized carrier.
        if models.extension_ids and name.startswith(("pair_", "plugin")):
            continue
        original = np.asarray(getattr(carrier, name))
        if original.size == 0 and all(np.size(getattr(m, name)) == 0 for m in models.originals):
            continue
        fields = []
        for row, host in enumerate(models.originals):
            values = np.asarray(getattr(host, name))
            if name.startswith("geom_"):
                if name == "geom_dataid":
                    values = values.copy()
                    meshes = host.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH)
                    values[meshes] = models.mesh_ids[row][values[meshes]]
                field = original.copy()
                field[models.slots[row]] = values
            else:
                field = values
            if field.shape != original.shape:
                raise ValueError(f"ENV {row}: incompatible native topology: {name} {field.shape} != {original.shape}")
            fields.append(field)
        if all(np.array_equal(field, original) for field in fields):
            continue
        if spec.shape[:1] != ("*",):
            raise ValueError(f"{name}: native model field must match across mixed ENVs")
        native = getattr(device_model, name)
        # Native compound elements (vec3/mat33) include implicit trailing scalar dimensions.
        tail = (*native.shape[1:], *getattr(native.dtype, "_ek_shape", ()))
        setattr(
            device_model,
            name,
            ek.array(np.stack(fields).reshape(len(fields), *tail), dtype=native.dtype, device=device),
        )
