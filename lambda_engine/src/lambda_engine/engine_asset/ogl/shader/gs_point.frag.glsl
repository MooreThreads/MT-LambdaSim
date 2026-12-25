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

in vec3 v_color;
in float v_alpha;

out vec4 frag_color;

void main() {
    if (v_alpha < (1.0 / 255.0)) {
        discard;
    }
    vec2 uv = gl_PointCoord * 2.0 - vec2(1.0);
    if (dot(uv, uv) > 1.0) {
        discard;
    }
    frag_color = vec4(v_color, 1.0);
}
