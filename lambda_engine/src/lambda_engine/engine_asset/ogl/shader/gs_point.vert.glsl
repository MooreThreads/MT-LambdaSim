#version 330 core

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

layout(location = 0) in vec4 pos_opa;
layout(location = 1) in vec4 sh_dc_pad;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;
uniform float point_size_px;
uniform float opacity_modifier;

out vec3 v_color;
out float v_alpha;

const float SH_C0 = 0.28209479177387814;

void main() {
    gl_Position = projection * view * model * vec4(pos_opa.xyz, 1.0);
    gl_PointSize = point_size_px;
    v_color = clamp(SH_C0 * sh_dc_pad.xyz + vec3(0.5), vec3(0.0), vec3(1.0));
    v_alpha = clamp(pos_opa.w * opacity_modifier, 0.0, 1.0);
}
