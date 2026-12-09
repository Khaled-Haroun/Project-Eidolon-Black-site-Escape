#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;
layout (location = 3) in vec3 aColor;
layout (location = 4) in float aMatType;

// Coordinate System Matrices (CS352 Lab 06 & Lab 07: Local -> World -> View -> Clip)
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 TexCoord;
out vec3 vColor;
out float vMatType;

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(model) * aNormal);
    TexCoord = aTexCoord;
    vColor = aColor;
    vMatType = aMatType;

    // Multiply right-to-left: model -> view -> projection (Lab 07)
    gl_Position = projection * view * worldPos;
}
