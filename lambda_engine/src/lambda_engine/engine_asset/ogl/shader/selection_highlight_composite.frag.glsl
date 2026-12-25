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

uniform sampler2D highlight_mask;
uniform vec3 highlight_color;
uniform ivec2 highlight_size;
uniform uint downsample_factor;

out vec4 out_color;

void main()
{
    ivec2 screen_pixel = ivec2(gl_FragCoord.xy);
    ivec2 mask_pixel = screen_pixel / int(downsample_factor);
    mask_pixel = clamp(mask_pixel, ivec2(0), highlight_size - ivec2(1));
    float mask = texelFetch(highlight_mask, mask_pixel, 0).r;
    if (mask < 0.5) {
        discard;
    }
    out_color = vec4(highlight_color, 1.0);
}
