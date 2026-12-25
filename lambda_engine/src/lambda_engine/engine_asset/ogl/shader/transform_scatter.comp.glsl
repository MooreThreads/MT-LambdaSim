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

layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer ChangedIds { uint changed_ids[]; };
layout(std430, column_major, binding = 1) readonly buffer ChangedMatrices { mat4 changed_matrices[]; };
layout(std430, column_major, binding = 2) buffer WorldMatrices { mat4 world_matrices[]; };
uniform uint ChangedCount;
void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i >= ChangedCount) return;
    world_matrices[changed_ids[i]] = changed_matrices[i];
}
