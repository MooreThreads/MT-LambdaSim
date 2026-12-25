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

attribute vec3 position;
attribute vec2 uv;
uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;
uniform vec3 base_color_uv_transform_u;
uniform vec3 base_color_uv_transform_v;
varying vec3 world_position;
varying vec2 vertex_uv;

void main()
{
    vec4 world = model * vec4(position, 1.0);
    gl_Position = projection * view * world;
    world_position = world.xyz;
    // Transform in the authored USD UV domain before Qt's image-origin conversion.
    vec3 source_uv = vec3(uv, 1.0);
    vec2 transformed_uv = vec2(dot(base_color_uv_transform_u, source_uv),
                               dot(base_color_uv_transform_v, source_uv));
    vertex_uv = vec2(transformed_uv.x, 1.0 - transformed_uv.y);
}
