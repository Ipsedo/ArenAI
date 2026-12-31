// height fog: base density at height 0, decaying exponentially with world
// height so the fog settles in the valleys; calibrated for a far plane of
// ~3500 units (the SSAO pass fades with the same FOG_DENSITY)
const float FOG_DENSITY = 0.0014;
const float FOG_HEIGHT_FALLOFF = 0.0035;

// optical depth from the camera (view-space origin) to a view-space position,
// integrated exactly; world_up: up axis in view space (xyz), camera height (w)
float fog_optical_depth(vec3 position, vec4 world_up) {
    float t = FOG_HEIGHT_FALLOFF * dot(world_up.xyz, position);
    float height_integral = abs(t) > 1e-3 ? (1.0 - exp(-t)) / t : 1.0 - 0.5 * t;

    return FOG_DENSITY * exp(-FOG_HEIGHT_FALLOFF * world_up.w) * height_integral
           * length(position);
}
