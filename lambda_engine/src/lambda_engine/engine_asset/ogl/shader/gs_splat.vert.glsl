#version 430 core

/*
 * Copyright 2026 Moore Threads
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

struct ScreenSplat {
    vec4 ndc_depth_valid;
    vec4 axes_px;
    vec4 sigma_xy;
    vec4 color_opa;
};

layout(std430, binding = 5) readonly buffer ScreenSplats {
    ScreenSplat screen_splats[];
};

layout(std430, binding = 6) readonly buffer SortedIndices {
    uint sorted_indices[];
};

uniform vec2 inv_viewport_half;   // vec2(2.0 / width, 2.0 / height)

out vec2 v_sigma;
out vec3 v_color;
out float v_opacity;

const vec2 QUAD_CORNERS[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
);

void main() {
    uint sid = sorted_indices[gl_InstanceID];
    ScreenSplat s = screen_splats[sid];
    if (s.ndc_depth_valid.w < 0.5) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        v_sigma = vec2(10.0);
        v_color = vec3(0.0);
        v_opacity = 0.0;
        return;
    }

    vec2 corner = QUAD_CORNERS[gl_VertexID];
    vec2 axis1_px = s.axes_px.xy;
    vec2 axis2_px = s.axes_px.zw;
    vec2 offset_px = corner.x * axis1_px + corner.y * axis2_px;
    vec2 ndc_xy = s.ndc_depth_valid.xy + offset_px * inv_viewport_half;

    gl_Position = vec4(ndc_xy, s.ndc_depth_valid.z, 1.0);
    v_sigma = vec2(corner.x * s.sigma_xy.x, corner.y * s.sigma_xy.y);
    v_color = s.color_opa.rgb;
    v_opacity = s.color_opa.a;
}
