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

"""Verify the USD volume boundary, discrete gas layer, and native renderer contracts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ektro.tests.devices import get_devices

from lambdasim import (
    SECONDARY_BUBBLE,
    DFSPHConfig,
    DFSPHSolver,
    EktroRenderBackend,
    FluidParticleSource,
    RenderConfig,
    Scene,
    SecondaryDisplay,
    SecondaryParticleLayer,
)
from lambdasim.geometry import ParticleSurface
from lambdasim.rendering.continuum import build_particle_render_geometries
from lambdasim.rendering.foam import FoamMaterial
from lambdasim.rendering.types import PBRMaterial, RenderScene
from lambdasim.solvers.dfsph.solver import SecondarySnapshot

ASSET = Path(__file__).resolve().parents[2] / "assets/fluid/beer_foam.usda"


class RecordedPool(DFSPHSolver):
    """Replay a frozen gas observation alongside a real inactive liquid slot."""

    def __init__(self, sample):
        super().__init__(config=DFSPHConfig(world_min=(-0.05,) * 3, world_max=(0.05,) * 3))
        self.sample = sample

    @property
    def secondary_enabled(self):
        return True

    def get_secondary_particles(self, *, env_id):
        assert env_id == 0
        return self.sample


def _render_layers(sample, *, device, offset, secondary_display):
    primary = PBRMaterial()
    with Scene(num_envs=1) as scene:
        solver = scene.add_solver(RecordedPool(sample))
        liquid = scene.add_particles(
            FluidParticleSource(positions=[(0, 0, 0)], active=[0]),
            solver=solver,
            material=primary,
            secondary_display=secondary_display,
        )
        scene.finalize(device=device)
        geoms, mats = build_particle_render_geometries((liquid,), env_id=0, device=device, material_offset=offset - 1)
        assert mats[0] is primary
        return geoms, mats[1:]


def test_authored_foam_material_and_integrator_settings():
    material = FoamMaterial.from_usd(ASSET)
    assert material.foam_extinction == 155 and material.foam_scale == 58.125
    assert material.foam_albedo == pytest.approx((1, 0.97144258, 0.97144258))
    assert material.foam_reflection == pytest.approx(0.1)
    assert material.foam_bump == pytest.approx(0.02)
    assert material.foam_phase == 0
    np.testing.assert_array_equal(material.foam_coordinates, np.eye(3, 4))
    assert material.albedo == pytest.approx((0.93, 0.91, 0.82))
    config = RenderConfig(
        domelight=True,
        spp=256,
        max_bounce=16,
        max_volume_bounces=4,
        enable_taa=False,
        enable_denoising=False,
        enable_oidn_denoising=False,
    )
    with pytest.raises(NotImplementedError, match="max_volume_bounces"):
        EktroRenderBackend().prepare(RenderScene(), config=config, device="cpu")



@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ('defaultPrim = "BeerFoam"', 'defaultPrim = "Other"', "default Material"),
        ('"UsdPreviewSurface"', '"Unknown"', "connected UsdPreviewSurface"),
        ("inputs:roughness =", "inputs:unused =", "constant PreviewSurface input roughness"),
        ("pathTracer:foam:extinction", "pathTracer:foam:absent", "missing pathTracer:foam:extinction"),
        ("extinction = 155", "extinction = -1", "foam_extinction"),
        ("float pathTracer:foam:scale = 58.125", 'string pathTracer:foam:scale = "oops"', "foam:scale expects"),
        ("(0.93, 0.91, 0.82)", "(nan, 0.91, 0.82)", "finite RGB"),
        (
            "outputs:surface.connect = </BeerFoam/PreviewSurface.outputs:surface>",
            "outputs:surface",
            "connected UsdPreviewSurface",
        ),
        ("(0, 0, 1, 0)", "", "foam_coordinates"),
    ],
)
def test_invalid_foam_asset(tmp_path, before, after, error):
    asset = tmp_path / "foam.usda"
    asset.write_text(ASSET.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        FoamMaterial.from_usd(asset)


@pytest.mark.parametrize("device", get_devices())
def test_closed_oriented_carrier_volume_and_disjoint_spray(device):
    positions = np.array(
        [(x, y, z) for x in (-0.002, 0.002) for y in (-0.002, 0.002) for z in (-0.002, 0.002)] + [(0.03, 0, 0)],
        dtype=np.float32,
    )
    sample = SecondarySnapshot(positions, np.full(9, 0.002, np.float32), np.array([3] * 8 + [1]))
    surface = ParticleSurface(
        bounds=((-0.04,) * 3, (0.04,) * 3), voxel_size=0.0015, support_radius=0.009, sparse=True, max_blocks=256
    )
    material = FoamMaterial.from_usd(ASSET)
    style = SecondaryDisplay.with_foam(surface=surface, material=material)
    assert style.discrete.kinds == (0, 1, 2)
    geoms, mats = _render_layers(sample, secondary_display=style, device=device, offset=7)
    assert mats[0] is material and [g.material_id for g in geoms] == [7, 8]
    vertices = geoms[0].positions.to_numpy()
    triangles = vertices[geoms[0].indices.to_numpy()]
    edges = np.concatenate([geoms[0].indices.to_numpy()[:, pair] for pair in ((0, 1), (1, 2), (2, 0))])
    assert (np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2).all()
    assert (triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])).sum() > 0
    assert vertices[:, 0].max() < 0.02
    assert geoms[1].positions.shape == (6, 3) and geoms[1].positions.to_numpy()[:, 0].min() > 0.02

    # With no bubbles the filtered style emits only the same carrier boundary.
    geoms, mats = _render_layers(
        sample,
        secondary_display=replace(style, discrete=SecondaryParticleLayer(kinds=(SECONDARY_BUBBLE,))),
        device=device,
        offset=7,
    )
    assert mats == [material] and [g.material_id for g in geoms] == [7]
    assert geoms[0].indices.shape == (len(triangles), 3)


@pytest.mark.parametrize("device", get_devices())
def test_only_discrete_bubbles_keep_their_centres_and_relative_radii(device):
    centres = np.array([(0, 0, 0), (0.02, 0, 0), (0, 0.015, 0), (0, 0, 0.01)], dtype=np.float32)
    radii = np.array([0.002, 0.003, 0.001, 0.004], dtype=np.float32)
    sample = SecondarySnapshot(centres, radii, np.array([2, 1, 0, 2]))
    air = PBRMaterial(ior=1.00045, roughness=0.035, opacity=0.07, opacity_mode="transparent")
    style = SecondaryDisplay(
        discrete=SecondaryParticleLayer(kinds=(SECONDARY_BUBBLE,), radius_scale=0.70, material=air)
    )
    geoms, mats = _render_layers(sample, secondary_display=style, device=device, offset=3)
    assert len(mats) == 1 and mats[0] is air
    assert [g.material_id for g in geoms] == [3]
    vertices = geoms[0].positions.to_numpy().reshape(2, 6, 3)
    np.testing.assert_allclose(vertices.mean(axis=1), centres[[0, 3]], atol=1e-8)
    np.testing.assert_allclose(vertices.max(axis=1)[:, 0] - centres[[0, 3], 0], 0.70 * radii[[0, 3]])
    assert geoms[0].normals.shape == (12, 3)
    hidden = sample.kind != 2
    no_bubbles = SecondarySnapshot(centres[hidden], radii[hidden], sample.kind[hidden])
    geoms, mats = _render_layers(no_bubbles, secondary_display=style, device=device, offset=3)
    assert not geoms and not mats


@pytest.mark.parametrize("kinds", [(-1,), (4,), (0, 0), (True,), (1.0,), ()])
def test_invalid_secondary_kinds(kinds):
    with pytest.raises(ValueError, match="kinds"):
        SecondaryParticleLayer(kinds=kinds)


def test_secondary_scene_declaration_errors():
    with Scene(num_envs=1) as scene:
        with pytest.raises(ValueError, match="visible"):
            scene.add_particles(None, solver=None, visible=False, secondary_display=SecondaryDisplay())
        with pytest.raises(TypeError, match="secondary_display"):
            scene.add_particles(None, solver=None, secondary_display=PBRMaterial())


@pytest.mark.parametrize("budget", [True, -1, 0.5])
def test_volume_budget_requires_a_nonnegative_integer(budget):
    with pytest.raises(ValueError, match="max_volume_bounces"):
        RenderConfig(max_volume_bounces=budget)
