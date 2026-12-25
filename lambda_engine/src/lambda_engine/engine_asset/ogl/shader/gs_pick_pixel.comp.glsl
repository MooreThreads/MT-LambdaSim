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

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct ScreenSplat {
    vec4 ndc_depth_valid;   // (ndc_x, ndc_y, ndc_z, valid_flag)
    vec4 axes_px;           // (axis1_x, axis1_y, axis2_x, axis2_y) in pixels
    vec4 sigma_xy;          // (r1 / std1, r2 / std2, 0.0, 0.0)
    vec4 color_opa;         // (r, g, b, opacity)
};

struct PickHit {
    float depth01;          // OpenGL depth buffer space [0, 1] = ndc_z * 0.5 + 0.5
    float alpha;            // Effective splat alpha at query_px in [1/255, 0.99] (or 1.0 in point mode)
    uint object_id;         // ViewportGaussianSplat.object_id
    uint pad;
};

layout(std430, binding = 0) readonly buffer SplatPosOpa {
    vec4 pos_opa[];
};

layout(std430, binding = 5) readonly buffer ScreenSplats {
    ScreenSplat screen_splats[];
};

layout(std430, binding = 6) buffer PickBuffer {
    uint hit_count;
    uint overflow_count;
    uint pad0;
    uint pad1;
    PickHit hits[];
};

uniform uint splat_count;
uniform uint object_id;
uniform uint max_hits;
uniform int pick_mode;            // 0 = splat (screen_splats), 1 = point (pos_opa + mvp)
uniform vec2 viewport_size;       // (width, height) in framebuffer pixels
uniform vec2 query_px;            // OpenGL bottom-left pixel center (gl_x + 0.5, gl_y + 0.5)
uniform float max_depth01;        // Reject hits behind foreground opaque mesh depth
uniform float opacity_modifier;   // Used in point mode
uniform float point_radius_px;    // Used in point mode (1.5 px for 3 px points)
uniform mat4 mvp;                 // Used in point mode

void record_hit(float depth01, float alpha) {
    uint slot = atomicAdd(hit_count, 1u);
    if (slot < max_hits) {
        hits[slot].depth01 = depth01;
        hits[slot].alpha = alpha;
        hits[slot].object_id = object_id;
        hits[slot].pad = 0u;
    } else {
        atomicAdd(overflow_count, 1u);
    }
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= splat_count) {
        return;
    }

    if (pick_mode == 1) {
        vec4 po = pos_opa[idx];
        float alpha = clamp(po.w * opacity_modifier, 0.0, 1.0);
        if (alpha < (1.0 / 255.0)) {
            return;
        }
        vec4 clip = mvp * vec4(po.xyz, 1.0);
        if (clip.w <= 1e-6) {
            return;
        }
        vec3 ndc = clip.xyz / clip.w;
        if (ndc.z < -1.0 || ndc.z > 1.0 || abs(ndc.x) > 1.05 || abs(ndc.y) > 1.05) {
            return;
        }
        float depth01 = ndc.z * 0.5 + 0.5;
        if (depth01 >= max_depth01) {
            return;
        }
        vec2 center_px = (ndc.xy * 0.5 + 0.5) * viewport_size;
        vec2 d = query_px - center_px;
        if (dot(d, d) > point_radius_px * point_radius_px) {
            return;
        }
        record_hit(depth01, 1.0);
        return;
    }

    ScreenSplat s = screen_splats[idx];
    if (s.ndc_depth_valid.w < 0.5) {
        return;
    }
    float ndc_z = s.ndc_depth_valid.z;
    if (ndc_z < -1.0 || ndc_z > 1.0) {
        return;
    }
    float depth01 = ndc_z * 0.5 + 0.5;
    if (depth01 >= max_depth01) {
        return;
    }

    vec2 center_px = (s.ndc_depth_valid.xy * 0.5 + 0.5) * viewport_size;
    vec2 d = query_px - center_px;
    vec2 axis1_px = s.axes_px.xy;
    vec2 axis2_px = s.axes_px.zw;

    // Fast AABB rejection before projecting onto rotated ellipse axes.
    vec2 extent = abs(axis1_px) + abs(axis2_px);
    if (abs(d.x) > extent.x || abs(d.y) > extent.y) {
        return;
    }

    float len1_sq = dot(axis1_px, axis1_px);
    float len2_sq = dot(axis2_px, axis2_px);
    if (len1_sq <= 1e-8 || len2_sq <= 1e-8) {
        return;
    }
    float cx = dot(d, axis1_px) / len1_sq;
    float cy = dot(d, axis2_px) / len2_sq;
    if (abs(cx) > 1.0 || abs(cy) > 1.0) {
        return;
    }

    vec2 sigma = vec2(cx * s.sigma_xy.x, cy * s.sigma_xy.y);
    float r2 = dot(sigma, sigma);
    if (r2 > 9.0) {
        return;
    }
    float alpha = min(0.99, s.color_opa.a * exp(-0.5 * r2));
    if (alpha < (1.0 / 255.0)) {
        return;
    }

    record_hit(depth01, alpha);
}
