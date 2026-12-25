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

layout(location=0) in vec3 position;
layout(location=3) in uint piece_transform_id;
layout(std430, column_major, binding=2) readonly buffer WorldMatrices { mat4 world_matrices[]; };
uniform mat4 projection;
uniform mat4 view;
uniform uint draw_transform_id;
uniform bool use_piece_transform_id;
out vec3 world_position;

void main()
{
    uint id = use_piece_transform_id ? piece_transform_id : draw_transform_id;
    vec4 world = world_matrices[id] * vec4(position, 1.0);
    gl_Position = projection * view * world;
    world_position = world.xyz;
}
