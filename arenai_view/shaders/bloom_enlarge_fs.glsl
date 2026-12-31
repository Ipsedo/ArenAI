#version 450

layout(set = 1, binding = 0) uniform sampler2D u_coarse;
layout(set = 1, binding = 1) uniform sampler2D u_fine;

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 fragColor;

void main() {
    // 3x3 tent over the coarser level
    vec2 texel = 1.0 / vec2(textureSize(u_coarse, 0));
    vec3 sum = vec3(0.0);
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            sum += float((2 - abs(x)) * (2 - abs(y)))
                   * texture(u_coarse, v_uv + vec2(x, y) * texel).rgb;

    fragColor = vec4(texture(u_fine, v_uv).rgb + sum / 16.0, 1.0);
}
