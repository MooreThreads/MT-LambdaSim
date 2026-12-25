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

uniform vec3 camera_position;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform vec3 material_base_color;
uniform float material_roughness;
uniform float material_metallic;
uniform vec3 material_emissive_color;
uniform float material_ior;
uniform float material_opacity;
uniform int opacity_from_base_color_alpha;
uniform float material_opacity_threshold;
uniform int opacity_mode;
uniform sampler2D base_color_texture;
uniform int has_base_color_texture;
uniform int texture_is_srgb;
in vec3 sphere_position;
in vec3 sphere_normal;
in vec2 texture_uv;
out vec4 fragment_color;

vec3 decode_srgb(vec3 color)
{
    return mix(pow((color + 0.055) / 1.055, vec3(2.4)),
               color / 12.92, lessThanEqual(color, vec3(0.04045)));
}

vec3 encode_srgb(vec3 color)
{
    return mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055,
               12.92 * color, lessThanEqual(color, vec3(0.0031308)));
}

void main()
{
    vec3 base_color = material_base_color;
    vec4 base_sample = vec4(1.0);
    if (has_base_color_texture != 0) {
        base_sample = texture(base_color_texture, texture_uv);
        vec3 sampled = base_sample.rgb;
        if (texture_is_srgb != 0) {
            sampled = decode_srgb(sampled);
        }
        base_color *= sampled;
    }
    float opacity = opacity_from_base_color_alpha != 0 ? base_sample.a : material_opacity;
    if (material_opacity_threshold > 0.0) {
        if (opacity < material_opacity_threshold) discard;
        opacity = 1.0;
    }
    vec3 n = normalize(sphere_normal);
    vec3 l = normalize(light_dir);
    vec3 v = normalize(camera_position - sphere_position);
    float ndl = max(dot(n, l), 0.0);
    float ndv = max(dot(n, v), 0.0);
    vec3 diffuse_light = 0.05 * base_color * (1.0 - material_metallic);
    vec3 reflection = material_emissive_color;
    if (ndl > 0.0 && ndv > 0.0) {
        vec3 h = normalize(l + v);
        float ndh = max(dot(n, h), 0.0);
        float vdh = max(dot(v, h), 0.0);
        float alpha = max(material_roughness * material_roughness, 0.0025);
        float alpha2 = alpha * alpha;
        float denominator = ndh * ndh * (alpha2 - 1.0) + 1.0;
        float distribution = alpha2 / (3.141592653589793 * denominator * denominator);
        float k = (material_roughness + 1.0) * (material_roughness + 1.0) / 8.0;
        float geometry_v = ndv / (ndv * (1.0 - k) + k);
        float geometry_l = ndl / (ndl * (1.0 - k) + k);
        float dielectric = (1.0 - material_ior) / (1.0 + material_ior);
        vec3 f0 = mix(vec3(dielectric * dielectric), base_color, material_metallic);
        vec3 fresnel = f0 + (vec3(1.0) - f0) * pow(1.0 - vdh, 5.0);
        vec3 diffuse = (vec3(1.0) - fresnel) * (1.0 - material_metallic)
                       * base_color / 3.141592653589793;
        vec3 specular = distribution * geometry_v * geometry_l * fresnel / (4.0 * ndl * ndv);
        diffuse_light += diffuse * light_color * ndl;
        reflection += specular * light_color * ndl;
    }
    vec3 color = (opacity_mode == 1 ? diffuse_light : opacity * diffuse_light) + reflection;
    color = max(color, vec3(0.0));
    color = color / (vec3(1.0) + color);
    color = encode_srgb(color);
    float coverage = opacity;
    if (opacity_mode == 1) {
        color *= coverage;
    } else {
        // Thumbnail coverage preserves reflection at zero transmission opacity.
        coverage += (1.0 - coverage) * max(color.r, max(color.g, color.b));
    }
    fragment_color = vec4(color, coverage);
}
