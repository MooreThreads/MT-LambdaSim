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

"""Render a world-space collision OBJ from RigidEntity.export_collision_mesh to PNG.

Example:
    python examples/engine/render_collision_mesh.py microwave.obj microwave.png --highlight vhacd_081_0130
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.collections import PolyCollection

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def render(source: Path, output: Path, highlights: list[str], azimuth: float, elevation: float) -> None:
    """Draw orthographically, sorting the exported triangles back to front."""
    points, faces, highlighted = [], [], []
    selected = False
    for line in source.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "o":
            selected = any(text in line[2:] for text in highlights)
        elif fields[0] == "v":
            points.append([float(v) for v in fields[1:]])
        elif fields[0] == "f":
            faces.append([int(i) - 1 for i in fields[1:]])
            highlighted.append(selected)
    if not faces:
        raise ValueError(f"No exported collision triangles in {source}")
    a, e = np.radians([azimuth, elevation])
    right = np.array([np.cos(a), np.sin(a), 0])
    near = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    projected = np.asarray(points) @ np.stack([right, np.cross(near, right), near]).T
    triangles = projected[np.asarray(faces)]
    order = np.argsort(triangles[:, :, 2].mean(axis=1))
    colors = np.where(np.asarray(highlighted)[order], "#d34c37", "#aebfc8")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.add_collection(PolyCollection(triangles[order, :, :2], facecolors=colors, edgecolors="#556773", linewidths=.18))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(output, dpi=160, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--highlight", action="append", default=[], help="Geom name substring; repeat for several parts")
    parser.add_argument("--azimuth", type=float, default=20)
    parser.add_argument("--elevation", type=float, default=18)
    args = parser.parse_args()
    render(args.source, args.output, args.highlight, args.azimuth, args.elevation)
