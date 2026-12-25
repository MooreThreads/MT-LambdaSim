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

in vec3 position;
in vec3 normal;
in vec2 uv;
uniform mat4 projection;
uniform mat4 view;
uniform vec3 base_color_uv_transform_u;
uniform vec3 base_color_uv_transform_v;
out vec3 sphere_position;
out vec3 sphere_normal;
out vec2 texture_uv;

void main()
{
    sphere_position = position;
    sphere_normal = normal;
    // Apply USD UV transforms before converting to Qt's upper-left image origin.
    vec3 source_uv = vec3(uv, 1.0);
    vec2 transformed_uv = vec2(dot(base_color_uv_transform_u, source_uv),
                               dot(base_color_uv_transform_v, source_uv));
    texture_uv = vec2(transformed_uv.x, 1.0 - transformed_uv.y);
    gl_Position = projection * view * vec4(position, 1.0);
}
