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

layout(local_size_x=8, local_size_y=8) in;
layout(r32ui, binding=0) readonly uniform uimage2D winner_rank;
layout(r8ui, binding=1) readonly uniform uimage2D coverage;
layout(rgba8ui, binding=2) writeonly uniform uimage2D pick_id;
uniform usampler2D pick_tokens;
uniform uint token_width;

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(pick_id))))
        return;
    if (imageLoad(coverage, p).r == 0u) {
        imageStore(pick_id, p, uvec4(0u));
        return;
    }
    uint rank = imageLoad(winner_rank, p).r;
    ivec2 address = ivec2(rank % token_width, rank / token_width);
    imageStore(pick_id, p, texelFetch(pick_tokens, address, 0));
}
