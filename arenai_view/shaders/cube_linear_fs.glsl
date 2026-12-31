#version 450

layout(set = 0, binding = 0, std140) uniform FrameGlobals {
    vec4 u_light_pos;// world position of the sun (w unused)
};

layout(set = 1, binding = 0) uniform samplerCube u_cube_map;

layout(location = 0) in vec3 v_tex_coords;

layout(location = 0) out vec4 fragColor;

// radiance of the painted sun, whose image saturates at 1
const float SUN_RADIANCE = 12.0;
// cosines of the angles to the light where the boost ends and is full: the
// disc is painted 8 degrees away from the light direction
const float SUN_EDGE = 0.940;
const float SUN_CORE = 0.974;

void main() {
    vec3 color = pow(texture(u_cube_map, v_tex_coords).rgb, vec3(2.2));

    float alignment = dot(normalize(v_tex_coords), normalize(u_light_pos.xyz));
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float sun = smoothstep(SUN_EDGE, SUN_CORE, alignment) * smoothstep(0.6, 1.0, luma);

    fragColor = vec4(color * mix(1.0, SUN_RADIANCE, sun), 1.0);
}
