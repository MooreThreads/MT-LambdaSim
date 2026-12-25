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

uniform vec3 camera_position;
uniform sampler2D glyph_atlas;
uniform vec2 fade_range; // inverse squared-distance span, squared fade end
in vec3 world_position;
in vec2 atlas_uv;
in vec4 vertex_color;
noperspective in float line_edge;
noperspective in float line_spacing_pixels;
flat in int shape;
out vec4 frag_color;
void main() {
    float coverage;
    if (shape == 0) coverage = clamp(0.7 - 0.7 * abs(line_edge), 0.0, 0.4) * smoothstep(1.0, 3.0, line_spacing_pixels);
    else coverage = texture(glyph_atlas, atlas_uv).r;
    if (coverage == 0.0) discard;
    vec3 offset = world_position - camera_position;
    float fog = clamp((fade_range.y - dot(offset, offset)) * fade_range.x, 0.0, 1.0);
    fog = fog * fog * (3.0 - 2.0 * fog);
    if (fog == 0.0) discard;
    frag_color = vec4(vertex_color.rgb, vertex_color.a * coverage * fog);
}
