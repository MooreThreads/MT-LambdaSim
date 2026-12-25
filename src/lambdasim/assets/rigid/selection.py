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

"""Select backend-neutral rigid records from an immutable entity description."""

from __future__ import annotations

from dataclasses import dataclass

from lambdasim.assets.rigid.description import RigidEntityDesc


@dataclass(frozen=True, slots=True)
class RigidSelection:
    """Source rigid records selected for one backend compilation."""

    body_paths: tuple[str, ...]
    """Selected source link paths."""

    joint_paths: tuple[str, ...]
    """Selected source joint paths."""

    geom_paths: tuple[str, ...]
    """Selected source collision paths."""

    actuator_paths: tuple[str, ...]
    """Selected source drive paths."""

    world_geom_paths: tuple[str, ...]
    """Selected collision paths attached directly to world."""


def _is_descendant(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def select_rigid_description(
    description: RigidEntityDesc,
    *,
    src_paths: tuple[str, ...] = (),
    src_tags: tuple[str, ...] = (),
) -> RigidSelection:
    """Select rigid records using MuJoCo-compatible path and tag semantics."""

    if not isinstance(description, RigidEntityDesc):
        raise TypeError("description must be RigidEntityDesc")
    if not isinstance(src_paths, tuple) or any(
        not isinstance(path, str) or not path.startswith("/") for path in src_paths
    ):
        raise ValueError("src_paths must contain canonical absolute paths")
    if not isinstance(src_tags, tuple) or any(not isinstance(tag, str) or not tag for tag in src_tags):
        raise ValueError("src_tags must contain non-empty strings")
    paths = src_paths
    body_by_path = {body.path: body for body in description.bodies}
    joint_by_path = {joint.path: joint for joint in description.joints}
    geom_by_path = {geom.path: geom for geom in description.geoms}
    canonical_paths = dict(description.body_canonical_paths)

    path_bodies: set[str] = set()
    path_joints: set[str] = set()
    path_geoms: set[str] = set()
    path_articulations: set[str] = set()
    for path in paths:
        for articulation in description.articulations:
            if _is_descendant(articulation.path, path) or _is_descendant(path, articulation.path):
                path_articulations.add(articulation.path)
        for body_path in body_by_path:
            canonical = canonical_paths.get(body_path)
            if canonical is None and not body_path.startswith("/"):
                canonical = "/" + body_path
            if (
                path == "/"
                or _is_descendant(body_path, path)
                or (canonical is not None and _is_descendant(canonical, path))
            ):
                path_bodies.add(body_path)
        for joint_path in joint_by_path:
            if path == "/" or _is_descendant(joint_path, path):
                path_joints.add(joint_path)
        for geom_path in geom_by_path:
            if path == "/" or _is_descendant(geom_path, path):
                path_geoms.add(geom_path)

    tag_bodies: set[str] = set()
    tag_articulations: set[str] = set()
    for tag in src_tags:
        tag_bodies.update(body.path for body in description.bodies if tag in body.tags)
        tag_articulations.update(item.path for item in description.articulations if tag in item.tags)

    if not src_paths and not src_tags:
        selected_bodies = set(body_by_path)
        selected_articulations = {articulation.path for articulation in description.articulations}
        selected_joints = set(joint_by_path)
        selected_geoms = set(geom_by_path)
    elif src_paths and src_tags:
        selected_bodies = path_bodies & tag_bodies
        selected_articulations = path_articulations & tag_articulations
        selected_joints: set[str] = set()
        selected_geoms: set[str] = set()
    elif src_paths:
        selected_bodies = set(path_bodies)
        selected_articulations = set(path_articulations)
        selected_joints = set(path_joints)
        selected_geoms = set(path_geoms)
    else:
        selected_bodies = set(tag_bodies)
        selected_articulations = set(tag_articulations)
        selected_joints = set()
        selected_geoms = set()

    while True:
        before = (len(selected_bodies), len(selected_joints), len(selected_geoms))
        for articulation in description.articulations:
            if articulation.path in selected_articulations or selected_bodies.intersection(articulation.body_paths):
                selected_bodies.update(articulation.body_paths)
                selected_joints.update(articulation.joint_paths)
        for body_path in tuple(selected_bodies):
            parent = body_by_path[body_path].parent_path
            if parent is not None and parent not in body_by_path:
                raise ValueError(f"{body_path}: parent body {parent!r} is not in rigid description")
            if parent is not None:
                selected_bodies.add(parent)
        for joint in description.joints:
            if joint.child_body_path in selected_bodies or joint.path in selected_joints:
                selected_joints.add(joint.path)
                selected_bodies.add(joint.child_body_path)
                if joint.parent_body_path is not None:
                    selected_bodies.add(joint.parent_body_path)
        for geom in description.geoms:
            if geom.body_path in selected_bodies or geom.path in selected_geoms:
                selected_geoms.add(geom.path)
                if geom.body_path is not None:
                    selected_bodies.add(geom.body_path)
        if before == (len(selected_bodies), len(selected_joints), len(selected_geoms)):
            break

    if not selected_bodies and not selected_geoms and not selected_articulations:
        raise ValueError("src_paths/src_tags did not select any rigid body, articulation, or collider")
    selected_joints = {path for path in selected_joints if path in joint_by_path}
    selected_geoms = {path for path in selected_geoms if path in geom_by_path}
    selected_actuators = {actuator.path for actuator in description.actuators if actuator.joint_path in selected_joints}
    return RigidSelection(
        body_paths=tuple(body.path for body in description.bodies if body.path in selected_bodies),
        joint_paths=tuple(joint.path for joint in description.joints if joint.path in selected_joints),
        geom_paths=tuple(geom.path for geom in description.geoms if geom.path in selected_geoms),
        actuator_paths=tuple(
            actuator.path for actuator in description.actuators if actuator.path in selected_actuators
        ),
        world_geom_paths=tuple(
            geom.path for geom in description.geoms if geom.path in selected_geoms and geom.body_path is None
        ),
    )


__all__ = ["RigidSelection", "select_rigid_description"]
