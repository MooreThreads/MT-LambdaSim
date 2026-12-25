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

out vec4 fragment_color;
uniform float material_opacity;
uniform float material_opacity_threshold;
uniform vec3 color;
uniform int shading_mode;
uniform vec3 light_dir;
in vec3 world_position;

void main()
{
    float alpha = material_opacity;
    if (material_opacity_threshold > 0.0) {
        if (alpha < material_opacity_threshold) discard;
        alpha = 1.0;
    }
    if (shading_mode == 0) {
        fragment_color = vec4(color, alpha);
        return;
    }

    vec3 n = normalize(cross(dFdx(world_position), dFdy(world_position)));
    vec3 l = normalize(light_dir);
    float diffuse = abs(dot(n, l));
    vec3 shaded = color * (0.24 + 0.76 * diffuse);
    fragment_color = vec4(shaded, alpha);
}
