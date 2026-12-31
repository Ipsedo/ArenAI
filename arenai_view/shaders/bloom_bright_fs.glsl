#version 450

layout(set = 1, binding = 0) uniform sampler2D u_scene;

layout(location = 0) in vec2 v_uv;

layout(location = 0) out vec4 fragColor;

// soft luminance knee keeping only the brightest parts of the scene
// (sun glints, explosions, tracers)
const float THRESHOLD = 0.72;
const float KNEE = 0.25;

void main() {
    vec3 color = texture(u_scene, v_uv).rgb;
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));

    fragColor = vec4(color * smoothstep(THRESHOLD - KNEE, THRESHOLD + KNEE, luma), 1.0);
}
