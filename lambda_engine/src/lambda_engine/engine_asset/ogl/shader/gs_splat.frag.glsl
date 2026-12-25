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

in vec2 v_sigma;
in vec3 v_color;
in float v_opacity;

out vec4 frag_color;

void main() {
    float r2 = dot(v_sigma, v_sigma);
    if (r2 > 9.0) {
        discard;
    }
    float alpha = min(0.99, v_opacity * exp(-0.5 * r2));
    if (alpha < (1.0 / 255.0)) {
        discard;
    }
    frag_color = vec4(v_color * alpha, alpha);
}
