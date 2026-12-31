#version 450

layout(set = 1, binding = 0) uniform sampler2D u_source;

// luminance removed from the source: the glow threshold on the first
// reduction, 0 on the next ones
layout(push_constant) uniform Push { float u_threshold; };

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 fragColor;

// caps a lone glint, which would flicker as it crosses texels
const float MAX_RADIANCE = 16.0;

vec3 tap(vec2 offset) {
    vec3 color = texture(u_source, v_uv + offset / vec2(textureSize(u_source, 0))).rgb;
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    return color * max(min(luma, MAX_RADIANCE) - u_threshold, 0.0) / max(luma, 1e-4);
}

void main() {
    // 13 bilinear taps: a centre box of weight 1/2, four corner boxes of 1/8
    vec3 inner = tap(vec2(-1, -1)) + tap(vec2(1, -1)) + tap(vec2(-1, 1)) + tap(vec2(1, 1));
    vec3 edges = tap(vec2(-2, 0)) + tap(vec2(2, 0)) + tap(vec2(0, -2)) + tap(vec2(0, 2));
    vec3 corners = tap(vec2(-2, -2)) + tap(vec2(2, -2)) + tap(vec2(-2, 2)) + tap(vec2(2, 2));

    fragColor = vec4(
        inner * 0.125 + tap(vec2(0)) * 0.125 + edges * 0.0625 + corners * 0.03125, 1.0);
}
