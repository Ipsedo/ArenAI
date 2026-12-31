#version 450

// scattered sunlight (r) and view distance (g), at quarter resolution
layout(set = 1, binding = 0) uniform sampler2D u_light;
layout(set = 1, binding = 1) uniform sampler2D u_depth;

// projection terms: xy = (proj[0][0], proj[1][1]), zw = (proj[2][2], proj[3][2])
layout(push_constant) uniform Push { vec4 u_proj_info; };

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 fragColor;

// relative distance gap beyond which a neighbour belongs to another surface
const float GAP = 0.05;

void main() {
    float view_z = -u_proj_info.w / (texture(u_depth, v_uv).r + u_proj_info.z);
    vec2 on_plane = (v_uv * 2.0 - 1.0) / u_proj_info.xy;
    float dist = -view_z * length(vec3(on_plane, 1.0));

    // the 4x4 quarter-resolution texels around the pixel, those of its surface
    ivec2 size = textureSize(u_light, 0);
    ivec2 corner = ivec2(floor(v_uv * vec2(size) - 1.5));
    float sum = 0.0;
    float weight_sum = 0.0;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            vec2 texel =
                texelFetch(u_light, clamp(corner + ivec2(x, y), ivec2(0), size - 1), 0).rg;
            float weight = exp(-abs(texel.g - dist) / (GAP * dist)) + 1e-4;
            sum += weight * texel.r;
            weight_sum += weight;
        }

    fragColor = vec4(sum / weight_sum, 0.0, 0.0, 1.0);
}
