// density at height 0, per unit (shared with ssao_fs.glsl), and its decay with world height
const float FOG_DENSITY = 0.0014;
const float FOG_HEIGHT_FALLOFF = 0.0035;

// from the view-space origin to position; world_up: up axis in view space, camera height (w)
float fog_optical_depth(vec3 position, vec4 world_up) {
    float t = FOG_HEIGHT_FALLOFF * dot(world_up.xyz, position);
    float height_integral = abs(t) > 1e-3 ? (1.0 - exp(-t)) / t : 1.0 - 0.5 * t;

    return FOG_DENSITY * exp(-FOG_HEIGHT_FALLOFF * world_up.w) * height_integral
           * length(position);
}
