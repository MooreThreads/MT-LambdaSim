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

uniform mat4 mvp;
uniform vec4 surface; // framebuffer width/height, logical pixel scale, near
uniform vec4 levels;
uniform vec4 bounds;
uniform vec4 line_range0;
uniform vec4 line_range1;
uniform vec4 label_range0;
uniform vec4 label_range1;
uniform ivec4 counts;
uniform float pixel_ratio;
uniform float opacity;
uniform ivec2 extra_axes;
uniform vec3 camera_position;
uniform vec2 fade_range; // inverse squared-distance span, squared fade end
out vec3 world_position;
out vec2 atlas_uv;
out vec4 vertex_color;
noperspective out float line_edge;
noperspective out float line_spacing_pixels;
flat out int shape;

vec2 corner(int id) {
    if (id == 0 || id == 4) return vec2(0, 0);
    if (id == 1) return vec2(1, 0);
    if (id == 2 || id == 3) return vec2(1, 1);
    return vec2(0, 1);
}

void line_vertex(int id, int layer, mat4 matrix) {
    vec4 range = layer == 0 ? line_range0 : line_range1;
    float spacing = layer == 0 ? levels.x : levels.y;
    int tick = id / 6;
    bool vertical = tick < int(range.z);
    bool extra = layer == 1 && tick >= int(range.z + range.w);
    if (extra) vertical = tick - int(range.z + range.w) < extra_axes.x;
    float index = vertical ? range.x + float(tick) : range.y + float(tick - int(range.z));
    if (extra) index = 0.0;
    // Shared main lines are drawn by the coarse layer exactly once.
    if (layer == 0 && mod(index, 5.0) == 0.0) return;
    float weight = layer == 0 ? levels.z : 1.0;
    if (weight == 0.0) return;
    vec3 a = vertical ? vec3(index * spacing, bounds.y, 0) : vec3(bounds.x, index * spacing, 0);
    vec3 b = vertical ? vec3(index * spacing, bounds.w, 0) : vec3(bounds.z, index * spacing, 0);
    // All lines, including world axes, end at the same finite fade circle.
    float fixed_offset = vertical ? a.x - camera_position.x : a.y - camera_position.y;
    float extent_squared = fade_range.y - camera_position.z * camera_position.z - fixed_offset * fixed_offset;
    if (extent_squared <= 0.0) return;
    float extent = sqrt(extent_squared);
    float center = vertical ? camera_position.y : camera_position.x;
    float first = max(vertical ? a.y : a.x, center - extent);
    float last = min(vertical ? b.y : b.x, center + extent);
    if (first >= last) return;
    a = vertical ? vec3(a.x, first, 0) : vec3(first, a.y, 0);
    b = vertical ? vec3(b.x, last, 0) : vec3(last, b.y, 0);
    vec4 ca = matrix * vec4(a, 1), cb = matrix * vec4(b, 1);
    float da = ca.z + ca.w, db = cb.z + cb.w;
    if (da < 0.0 && db < 0.0) return;
    if (da < 0.0) {float t = da / (da - db); ca = mix(ca, cb, t); a = mix(a, b, t);}
    else if (db < 0.0) {float t = db / (db - da); cb = mix(cb, ca, t); b = mix(b, a, t);}
    vec2 delta = (cb.xy / cb.w - ca.xy / ca.w) * surface.xy;
    float size = length(delta);
    if (size < 0.001) return;
    vec2 normal = vec2(-delta.y, delta.x) / size;

    // Clip at exactly the existing fragment shader's zero-density boundary.
    bool is_axis = index == 0.0;
    vec4 density_step = matrix * (vertical ? vec4(spacing, 0, 0, 0) : vec4(0, spacing, 0, 0));
    float numerator = abs(dot(normal, (density_step.xy - ca.xy / ca.w * density_step.w) * surface.xy * .5)) / pixel_ratio;
    if (!is_axis) {
        float ea = numerator - ca.w, eb = numerator - cb.w;
        if (ea <= 0.0 && eb <= 0.0) return;
        if (ea < 0.0) {float t=ea/(ea-eb); ca=mix(ca,cb,t); a=mix(a,b,t);}
        else if (eb < 0.0) {float t=eb/(eb-ea); cb=mix(cb,ca,t); b=mix(b,a,t);}
    }
    vec2 c = corner(id % 6);
    vec4 clip = mix(ca, cb, c.x);
    float side = c.y * 2.0 - 1.0;
    clip.xy += normal * side * 1.4 / surface.xy * clip.w;
    gl_Position = clip;
    world_position = mix(a, b, c.x);
    line_edge = side;
    bool axis = index == 0.0;
    vec3 color = axis ? (vertical ? vec3(0.42, 0.75, 0.51) : vec3(0.82, 0.43, 0.36)) : vec3(0.57, 0.62, 0.65);
    vec4 step_clip = matrix * (vertical ? vec4(spacing, 0, 0, 0) : vec4(0, spacing, 0, 0));
    float perpendicular = abs(dot(normal, (step_clip.xy - ca.xy / ca.w * step_clip.w) * surface.xy * .5));
    line_spacing_pixels = axis ? 3.0 : perpendicular / clip.w / pixel_ratio;
    vertex_color = vec4(color, opacity * weight * (axis ? 2.4 : 1.5));
}

void label_vertex(int id, int layer, mat4 matrix) {
    vec4 range = layer == 0 ? label_range0 : label_range1;
    int cells = int(range.z * range.w);
    int cell = (id / 12) % cells;
    int group = id / (12 * cells);
    int axis = (id / 6) % 2;
    float spacing = levels.w * (layer == 0 ? 1.0 : 5.0);
    vec2 indices = range.xy + vec2(cell % int(range.z), cell / int(range.z));
    vec3 point = vec3(indices * spacing, 0);
    vec4 center = matrix * vec4(point, 1);
    if (center.w < surface.w) return;
    vec2 margin = vec2(surface.y / surface.x, 1.0) * (2.0 * surface.z * pixel_ratio / surface.y) * spacing;
    if (abs(center.x) > center.w + margin.x || abs(center.y) > center.w + margin.y) return;
    vec3 height = vec3(0, .14 * spacing, 0);
    vec4 top = matrix * vec4(point + height, 1);
    float pixels = length((top.xy / top.w - center.xy / center.w) * surface.xy * .5) / pixel_ratio;
    if (pixels < 18.0) return;
    float weight = layer == 0 ? 1.0 : 1.0 - smoothstep(18.0, 24.0, pixels / 5.0);
    if (weight == 0.0) return;
    float value = (axis == 0 ? indices.x : indices.y) * spacing;
    float number = floor(abs(value) + .5);
    int digits = number < 10.0 ? 1 : int(floor(log(number) / log(10.0) + .00001)) + 1;
    int sign_count = value < 0.0 ? 1 : 0;
    int groups = (digits + 1) / 2;
    if (group >= groups) return;
    int first_digits = digits % 2 == 0 ? 2 : 1;
    int start = group == 0 ? 0 : first_digits + sign_count + (group - 1) * 2;
    int symbols = group == 0 ? first_digits + sign_count : 2;
    float divisor = group == groups - 1 ? 1.0 : pow(100.0, float(groups - 1 - group));
    int pair = int(mod(floor(number / divisor + .00001), 100.0));
    bool negative_first = group == 0 && sign_count != 0;
    int tile = pair + (negative_first ? 100 : 0);
    float first_slot = group == 0 && first_digits == 1 && !negative_first ? 1.0 : 0.0;
    vec2 uv = corner(id % 6);
    float width = min(.087, .9 / float(digits + sign_count));
    vec2 text = vec2(.06 + (float(start) + uv.x * float(symbols)) * width, .04 + uv.y * .14) * spacing;
    point.xy += text - (axis == 0 ? vec2(0) : vec2((float(digits + sign_count) * width + .12) * spacing, 0));
    gl_Position = matrix * vec4(point, 1);
    world_position = point;
    atlas_uv = (vec2(float(tile % 10) * 96.0, float(tile / 10) * 64.0)
                + vec2((first_slot + uv.x * float(symbols)) * 32.0, (1.0 - uv.y) * 48.0)) / vec2(1024, 2048);
    vec3 color = axis == 0 ? vec3(.88, .57, .47) : vec3(.48, .80, .58);
    vertex_color = vec4(color, opacity * weight * smoothstep(18.0, 24.0, pixels));
    shape = 1;
}

void main() {
    gl_Position = vec4(2, 2, 2, 1);
    world_position = vec3(0);
    atlas_uv = vec2(0);
    vertex_color = vec4(0);
    line_edge = 0;
    line_spacing_pixels = 0;
    shape = 0;
    int id = gl_VertexID;
    mat4 matrix = mvp;
    if (id < counts.x) {line_vertex(id, 0, matrix); return;}
    id -= counts.x;
    if (id < counts.y) {line_vertex(id, 1, matrix); return;}
    id -= counts.y;
    if (id < counts.z) {label_vertex(id, 0, matrix); return;}
    label_vertex(id - counts.z, 1, matrix);
}
