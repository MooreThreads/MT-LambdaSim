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
uniform int opacity_from_base_color_alpha;
uniform float material_opacity_threshold;
uniform sampler2D base_color_texture;
uniform vec3 material_base_color;
uniform float material_roughness;
uniform float material_metallic;
uniform vec3 material_emissive_color;
uniform int has_base_color_texture;
uniform int shading_mode;
uniform vec3 light_dir;
in vec3 world_position;
in vec2 vertex_uv;

void main()
{
    vec3 base_color = material_base_color;
    vec4 base_sample = vec4(1.0);
    if (has_base_color_texture != 0) {
        base_sample = texture(base_color_texture, vertex_uv);
        base_color *= base_sample.rgb;
    }
    float alpha = opacity_from_base_color_alpha != 0
        ? base_sample.a : material_opacity;
    if (material_opacity_threshold > 0.0) {
        if (alpha < material_opacity_threshold) discard;
        alpha = 1.0;
    }
    if (shading_mode == 0) {
        fragment_color = vec4(
            base_color + material_emissive_color,
            alpha
        );
        return;
    }
    vec3 n = normalize(cross(dFdx(world_position), dFdy(world_position)));
    vec3 l = normalize(light_dir);
    float diffuse = abs(dot(n, l));
    float roughness = clamp(material_roughness, 0.0, 1.0);
    float metallic = clamp(material_metallic, 0.0, 1.0);
    float rough_diffuse = mix(diffuse * diffuse, diffuse, roughness);
    vec3 diffuse_color = base_color * (0.24 + 0.76 * rough_diffuse);
    vec3 metallic_color = base_color * (0.15 + 0.85 * rough_diffuse);
    vec3 shaded_color = mix(diffuse_color, metallic_color, metallic);
    shaded_color += material_emissive_color;
    fragment_color = vec4(shaded_color, alpha);
}
