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

layout(early_fragment_tests) in;
layout(r32ui, binding=0) uniform uimage2D winner_rank;
flat in uint pick_rank;
uniform int pick_stage;
layout(location=0) out uint out_coverage;

void main()
{
    if (pick_stage == 0) {
        out_coverage = 1u;
        return;
    }
    imageAtomicMin(winner_rank, ivec2(gl_FragCoord.xy), pick_rank);
}
