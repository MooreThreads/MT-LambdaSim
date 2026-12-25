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

layout(std430, binding = 0) readonly buffer SplatPosOpa {
    vec4 pos_opa[];
};

layout(std430, binding = 1) readonly buffer SplatRot {
    vec4 rot_xyzw[];
};

layout(std430, binding = 2) readonly buffer SplatScale {
    vec4 scale_pad[];
};

layout(std430, binding = 3) readonly buffer SplatShDc {
    vec4 sh_dc_pad[];
};

layout(std430, binding = 4) readonly buffer SplatShRest {
    uint sh_rest_packed[];
};

layout(std430, binding = 5) writeonly buffer ScreenSplats {
    ScreenSplat screen_splats[];
};

uniform uint splat_count;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform vec3 cam_pos_local;
uniform float focal_x;
uniform float focal_y;
uniform float tan_fov_x;
uniform float tan_fov_y;
uniform float cam_near;
uniform float cam_far;
uniform float scale_modifier;
uniform float opacity_modifier;
uniform float max_screen_radius;
uniform int active_sh_degree;
uniform uint sh_rest_stride_u32;

const float SH_C0 = 0.28209479177387814;
const float SH_C1 = 0.4886025119029199;
const float SH_C2_0 = 1.0925484305920792;
const float SH_C2_1 = -1.0925484305920792;
const float SH_C2_2 = 0.31539156525252005;
const float SH_C2_3 = -1.0925484305920792;
const float SH_C2_4 = 0.5462742152960396;
const float SH_C3_0 = -0.5900435899266435;
const float SH_C3_1 = 2.890611442640554;
const float SH_C3_2 = -0.4570457994644658;
const float SH_C3_3 = 0.3731763325901154;
const float SH_C3_4 = -0.4570457994644658;
const float SH_C3_5 = 1.445305721320277;
const float SH_C3_6 = -0.5900435899266435;

mat3 quat_xyzw_to_mat3(vec4 q) {
    float x = q.x;
    float y = q.y;
    float z = q.z;
    float w = q.w;
    float xx = x * x;
    float yy = y * y;
    float zz = z * z;
    float xy = x * y;
    float xz = x * z;
    float yz = y * z;
    float wx = w * x;
    float wy = w * y;
    float wz = w * z;
    return mat3(
        vec3(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
    );
}

float read_sh_f16(uint base_u32, uint elem_idx) {
    vec2 pair = unpackHalf2x16(sh_rest_packed[base_u32 + (elem_idx >> 1u)]);
    return ((elem_idx & 1u) == 0u) ? pair.x : pair.y;
}

vec3 read_sh_rgb(uint base_u32, uint k) {
    uint off = k * 3u;
    return vec3(
        read_sh_f16(base_u32, off),
        read_sh_f16(base_u32, off + 1u),
        read_sh_f16(base_u32, off + 2u)
    );
}

vec3 eval_sh_color(uint idx, vec3 pos_local, vec3 sh_dc) {
    vec3 result = SH_C0 * sh_dc;
    if (active_sh_degree >= 1 && sh_rest_stride_u32 > 0u) {
        vec3 dir = pos_local - cam_pos_local;
        float dir_len = length(dir);
        if (dir_len > 1e-8) {
            dir /= dir_len;
            float x = dir.x;
            float y = dir.y;
            float z = dir.z;
            uint base_u32 = idx * sh_rest_stride_u32;

            result += SH_C1 * (
                -y * read_sh_rgb(base_u32, 0u)
                + z * read_sh_rgb(base_u32, 1u)
                - x * read_sh_rgb(base_u32, 2u)
            );

            if (active_sh_degree >= 2) {
                float xx = x * x;
                float yy = y * y;
                float zz = z * z;
                float xy = x * y;
                float yz = y * z;
                float xz = x * z;
                result +=
                    SH_C2_0 * xy * read_sh_rgb(base_u32, 3u)
                    + SH_C2_1 * yz * read_sh_rgb(base_u32, 4u)
                    + SH_C2_2 * (2.0 * zz - xx - yy) * read_sh_rgb(base_u32, 5u)
                    + SH_C2_3 * xz * read_sh_rgb(base_u32, 6u)
                    + SH_C2_4 * (xx - yy) * read_sh_rgb(base_u32, 7u);

                if (active_sh_degree >= 3) {
                    result +=
                        SH_C3_0 * y * (3.0 * xx - yy) * read_sh_rgb(base_u32, 8u)
                        + SH_C3_1 * xy * z * read_sh_rgb(base_u32, 9u)
                        + SH_C3_2 * y * (4.0 * zz - xx - yy) * read_sh_rgb(base_u32, 10u)
                        + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * read_sh_rgb(base_u32, 11u)
                        + SH_C3_4 * x * (4.0 * zz - xx - yy) * read_sh_rgb(base_u32, 12u)
                        + SH_C3_5 * z * (xx - yy) * read_sh_rgb(base_u32, 13u)
                        + SH_C3_6 * x * (xx - 3.0 * yy) * read_sh_rgb(base_u32, 14u);
                }
            }
        }
    }
    return clamp(result + vec3(0.5), vec3(0.0), vec3(1.0));
}

void write_culled(uint idx) {
    screen_splats[idx].ndc_depth_valid = vec4(0.0, 0.0, 2.0, 0.0);
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= splat_count) {
        return;
    }

    vec4 po = pos_opa[idx];
    float opacity = clamp(po.w * opacity_modifier, 0.0, 1.0);
    if (opacity < (1.0 / 255.0)) {
        write_culled(idx);
        return;
    }

    vec3 pos_local = po.xyz;
    mat4 view_model = view * model;
    vec4 p_view4 = view_model * vec4(pos_local, 1.0);
    float tz = -p_view4.z;
    if (tz <= cam_near || tz >= cam_far) {
        write_culled(idx);
        return;
    }

    vec4 clip = projection * p_view4;
    if (clip.w <= 1e-6) {
        write_culled(idx);
        return;
    }
    vec3 ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35 || ndc.z < -1.0 || ndc.z > 1.0) {
        write_culled(idx);
        return;
    }

    // Clamp view-space tangents to guard band to prevent wide-angle Jacobian blowup.
    float lim_x = 1.3 * tan_fov_x;
    float lim_y = 1.3 * tan_fov_y;
    float tx = clamp(p_view4.x / tz, -lim_x, lim_x) * tz;
    float ty = clamp(p_view4.y / tz, -lim_y, lim_y) * tz;

    float inv_tz = 1.0 / tz;
    float inv_tz2 = inv_tz * inv_tz;
    vec3 j0 = vec3(focal_x * inv_tz, 0.0, focal_x * tx * inv_tz2);
    vec3 j1 = vec3(0.0, focal_y * inv_tz, focal_y * ty * inv_tz2);

    mat3 R = quat_xyzw_to_mat3(rot_xyzw[idx]);
    vec3 s = scale_pad[idx].xyz * scale_modifier;
    mat3 RS = mat3(R[0] * s.x, R[1] * s.y, R[2] * s.z);
    mat3 T = mat3(view_model) * RS;

    vec3 a = j0 * T;
    vec3 b = j1 * T;
    float cov_xx = dot(a, a) + 0.3;
    float cov_xy = dot(a, b);
    float cov_yy = dot(b, b) + 0.3;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det <= 1e-6) {
        write_culled(idx);
        return;
    }

    float mid = 0.5 * (cov_xx + cov_yy);
    float half_diff = 0.5 * (cov_xx - cov_yy);
    float disc = sqrt(max(0.0, half_diff * half_diff + cov_xy * cov_xy));
    float lambda1 = max(0.05, mid + disc);
    float lambda2 = max(0.05, mid - disc);

    vec2 e1;
    if (abs(cov_xy) > 1e-6) {
        vec2 v1 = vec2(lambda1 - cov_yy, cov_xy);
        vec2 v2 = vec2(cov_xy, lambda1 - cov_xx);
        e1 = normalize((dot(v1, v1) >= dot(v2, v2)) ? v1 : v2);
    } else {
        e1 = (cov_xx >= cov_yy) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    }
    vec2 e2 = vec2(-e1.y, e1.x);

    float std1 = sqrt(lambda1);
    float std2 = sqrt(lambda2);
    float r1 = min(3.0 * std1, max_screen_radius);
    float r2 = min(3.0 * std2, max_screen_radius);
    if (r1 < 0.25) {
        write_culled(idx);
        return;
    }

    vec3 color = eval_sh_color(idx, pos_local, sh_dc_pad[idx].xyz);

    screen_splats[idx].ndc_depth_valid = vec4(ndc.xy, ndc.z, 1.0);
    screen_splats[idx].axes_px = vec4(e1 * r1, e2 * r2);
    screen_splats[idx].sigma_xy = vec4(r1 / std1, r2 / std2, 0.0, 0.0);
    screen_splats[idx].color_opa = vec4(color, opacity);
}
