#include "fog.glsl"

// per-frame globals, bound once per renderer frame (set 0 of every scene pipeline)
layout(set = 0, binding = 0, std140) uniform FrameGlobals {
    vec4 u_light_pos;
    vec4 u_world_up; // world up axis in view space (xyz) and camera world height (w)
    vec4 u_fog_color;// rgb only, display-encoded
    vec4 u_sun_dir;  // unit vector toward the sun in view space (w unused)
};

layout(set = 1, binding = 0, std140) uniform Material {
    vec4 u_color;  // display-encoded
    vec4 u_surface;// metalness (x), roughness (y)
};

const float PI = 3.14159265;

// linear light, 1 = display white before exposure; the sun is given as the
// radiance leaving a white matte facet that faces it
const vec3 SUN_LIGHT = vec3(1.35, 1.23, 1.02);

// hemisphere ambient: cool from the sky, warm from the ground bounce, so the
// unlit facets keep a colour instead of going black
const vec3 SKY_AMBIENT = vec3(0.13, 0.16, 0.28);
const vec3 GROUND_AMBIENT = vec3(0.13, 0.11, 0.09);

// surroundings mirrored by the facets: ground, horizon, zenith
const vec3 GROUND_MIRROR = vec3(0.10, 0.09, 0.10);
const vec3 HORIZON_MIRROR = vec3(0.62, 0.68, 0.76);
const vec3 ZENITH_MIRROR = vec3(0.16, 0.28, 0.48);

// reflectance of a non-metal facing the viewer
const vec3 DIELECTRIC_F0 = vec3(0.04);

vec3 linear_from_display(vec3 color) { return pow(color, vec3(2.2)); }

// the surroundings seen along a direction of height up in [-1, 1], blurred by
// the roughness
vec3 mirrored_surroundings(float up, float roughness) {
    vec3 sky = mix(HORIZON_MIRROR, ZENITH_MIRROR, smoothstep(0.0, 0.8, up));
    float softness = mix(0.05, 0.9, roughness);
    return mix(GROUND_MIRROR, sky, smoothstep(-softness, softness, up));
}

// linear radiance of a flat facet; sun_visibility: 0 in cast shadow, 1 in the sun
vec3 facet_radiance(vec3 position, float sun_visibility) {
    // face normal from the screen-space derivatives; dFdy follows Vulkan's
    // downward window y, hence the operand order
    vec3 normal = normalize(cross(dFdy(position), dFdx(position)));
    vec3 view = normalize(-position);
    vec3 sun = u_sun_dir.xyz;
    vec3 half_vector = normalize(sun + view);

    float n_dot_l = max(dot(normal, sun), 0.0);
    float n_dot_v = max(dot(normal, view), 1e-3);
    float n_dot_h = max(dot(normal, half_vector), 0.0);

    vec3 base = linear_from_display(u_color.rgb);
    float metalness = u_surface.x;
    float roughness = u_surface.y;
    vec3 f0 = mix(DIELECTRIC_F0, base, metalness);
    vec3 albedo = base * (1.0 - metalness);

    // GGX lobe, Smith-Schlick visibility, Schlick Fresnel
    float alpha = max(roughness * roughness, 1e-3);
    float d = n_dot_h * n_dot_h * (alpha * alpha - 1.0) + 1.0;
    float distribution = alpha * alpha / (PI * d * d);
    float k = 0.5 * alpha;
    float visibility = 0.25 / ((n_dot_l * (1.0 - k) + k) * (n_dot_v * (1.0 - k) + k));
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(half_vector, view), 0.0), 5.0);

    vec3 sunlight = SUN_LIGHT * n_dot_l * sun_visibility;
    vec3 color = sunlight * ((1.0 - fresnel) * albedo + PI * distribution * visibility * fresnel);

    color += albedo
             * mix(GROUND_AMBIENT, SKY_AMBIENT, dot(normal, u_world_up.xyz) * 0.5 + 0.5);

    vec3 grazing = max(vec3(1.0 - roughness), f0);
    vec3 mirror_fresnel = f0 + (grazing - f0) * pow(1.0 - n_dot_v, 5.0);
    color += mirror_fresnel
             * mirrored_surroundings(dot(reflect(-view, normal), u_world_up.xyz), roughness);

    return mix(
        linear_from_display(u_fog_color.rgb), color,
        exp(-fog_optical_depth(position, u_world_up)));
}
