#version 450
#extension GL_GOOGLE_include_directive : require

#include "include/fog.glsl"

layout(set = 1, binding = 0) uniform sampler2D u_depth;
// depth seen from the sun, 1 where nothing casts
layout(set = 1, binding = 1) uniform sampler2D u_shadow_map;

layout(push_constant) uniform Push {
    // view space -> shadow map uv and depth
    mat4 u_shadow_from_view;
    // projection terms: xy = (proj[0][0], proj[1][1]), zw = (proj[2][2], proj[3][2])
    vec4 u_proj_info;
    vec4 u_world_up;// view space, camera height (w)
    vec4 u_sun_dir; // view space (w unused)
};

layout(location = 0) in vec2 v_uv;

// scattered sunlight (r), view distance of the pixel (g)
layout(location = 0) out vec4 fragColor;

const float PI = 3.14159265;

const int NB_STEPS = 16;
// marched distance, the reach of the shadow map with its corners
const float MARCH_DISTANCE = 700.0;
const float SHADOW_BIAS = 0.001;
// fraction of the shadow-map border over which shadows fade out
const float EDGE_FADE = 0.15;

// share of the light scattered forward, the rest evenly in every direction
const float FORWARD_SHARE = 0.65;
const float FORWARD_ANISOTROPY = 0.72;

// scattered share of the light per direction, 1 = even scattering
float phase(float cos_angle) {
    float g = FORWARD_ANISOTROPY;
    float forward = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_angle, 1.5);
    return mix(1.0, forward, FORWARD_SHARE);
}

float sunlit(vec3 position) {
    vec3 coord = (u_shadow_from_view * vec4(position, 1.0)).xyz;
    vec2 to_edge = min(coord.xy, 1.0 - coord.xy);
    float fade = smoothstep(0.0, EDGE_FADE, min(to_edge.x, to_edge.y));
    if (fade <= 0.0 || coord.z > 1.0) return 1.0;

    float lit = step(coord.z - SHADOW_BIAS, textureLod(u_shadow_map, coord.xy, 0.0).r);
    return mix(1.0, lit, fade);
}

void main() {
    float view_z = -u_proj_info.w / (texture(u_depth, v_uv).r + u_proj_info.z);
    // the uv origin is top-left, view space y points up
    vec3 position =
        vec3((v_uv * 2.0 - 1.0) * vec2(1.0, -1.0) * -view_z / u_proj_info.xy, view_z);

    float dist = length(position);
    vec3 ray = position / dist;
    float reach = min(dist, MARCH_DISTANCE);

    // interleaved gradient noise: neighbouring pixels sample different depths
    float offset = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

    // steps growing with the distance
    float light = 0.0;
    float transmitted = 1.0;
    for (int i = 0; i < NB_STEPS; i++) {
        float end = float(i + 1) / float(NB_STEPS);
        float t = (float(i) + offset) / float(NB_STEPS);

        // light scattered within the step and not absorbed before the camera
        float further = exp(-fog_optical_depth(ray * reach * end * end, u_world_up));
        light += sunlit(ray * reach * t * t) * (transmitted - further);
        transmitted = further;
    }
    // beyond the march, no cast shadow: the exact integral
    light += transmitted - exp(-fog_optical_depth(position, u_world_up));

    fragColor = vec4(light * phase(dot(ray, u_sun_dir.xyz)), dist, 0.0, 1.0);
}
