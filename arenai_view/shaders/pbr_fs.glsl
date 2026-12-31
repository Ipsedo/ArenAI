#version 450
#extension GL_GOOGLE_include_directive : require

#include "include/pbr_facet.glsl"

layout(location = 0) in vec3 v_position;

layout(location = 0) out vec4 fragColor;

void main() { fragColor = vec4(facet_radiance(v_position, 1.0), u_color.a); }
