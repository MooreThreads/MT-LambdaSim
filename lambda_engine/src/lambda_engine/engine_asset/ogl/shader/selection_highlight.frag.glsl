#version 130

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

uniform usampler2D object_id_texture;
uniform uint selected_object_id;
uniform uint selected_view_code;
uniform ivec2 object_id_size;
uniform ivec2 highlight_size;
uniform uint downsample_factor;

out vec4 out_mask;

bool matches(uvec4 pixel)
{
    if (selected_view_code == 0u) {
        return pixel.a == selected_object_id;
    }
    uint view_code = (pixel.r << 16u) | (pixel.g << 8u) | pixel.b;
    return pixel.a == selected_object_id && view_code == selected_view_code;
}

int coverage_count(ivec2 block, out int valid_count)
{
    int count = 0;
    valid_count = 0;
    int factor = int(downsample_factor);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            if (x >= factor || y >= factor) {
                continue;
            }
            ivec2 source = block * factor + ivec2(x, y);
            if (source.x >= object_id_size.x || source.y >= object_id_size.y) {
                continue;
            }
            valid_count += 1;
            if (matches(texelFetch(object_id_texture, source, 0))) {
                count += 1;
            }
        }
    }
    return count;
}

bool block_contains_target(ivec2 block)
{
    if (
        block.x < 0 || block.y < 0
        || block.x >= highlight_size.x
        || block.y >= highlight_size.y
    ) {
        return false;
    }
    int valid_count = 0;
    return coverage_count(block, valid_count) > 0;
}

void main()
{
    ivec2 block = ivec2(gl_FragCoord.xy);
    int valid_count = 0;
    int count = coverage_count(block, valid_count);
    if (count == 0) {
        out_mask = vec4(0.0);
        return;
    }

    bool partial = count < valid_count;
    bool adjacent_to_background = (
        !block_contains_target(block + ivec2(-1, 0))
        || !block_contains_target(block + ivec2(1, 0))
        || !block_contains_target(block + ivec2(0, -1))
        || !block_contains_target(block + ivec2(0, 1))
    );
    if (partial || adjacent_to_background) {
        out_mask = vec4(1.0);
        return;
    }
    out_mask = vec4(0.0);
}
