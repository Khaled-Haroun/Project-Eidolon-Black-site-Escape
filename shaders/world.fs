#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 TexCoord;
in vec3 vColor;
in float vMatType;

// Multi-Texture Samplers (CS352 Lab 05: Texture Units 0, 1, 2)
uniform sampler2D texture1;   // Unit 0: Diffuse Map (panel_diffuse / crate_diffuse / core_diffuse)
uniform sampler2D texture2;   // Unit 1: Specular Map (panel_specular / crate_specular / core_specular)
uniform sampler2D texture3;   // Unit 2: Kinetic Chevron Overlay (chevron_overlay)

uniform vec3 uCamPos;
uniform float uTime;
uniform float uAlpha;
uniform float uAlertPulse;

uniform int uNumPointLights;
uniform vec4 uPointPosRad[16];
uniform vec3 uPointColor[16];

uniform int uNumSpotLights;
uniform vec4 uSpotPosRange[8];
uniform vec4 uSpotDirCos[8];
uniform vec3 uSpotColor[8];

out vec4 FragColor;

void main()
{
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 baseCol = vColor;
    float emissive = 0.0;
    float outAlpha = uAlpha;

    // Sample diffuse and specular maps using interpolated UV coordinates (Lab 05)
    vec3 texDiff = texture(texture1, TexCoord).rgb;
    float specStrength = texture(texture2, TexCoord).r;

    int mat = int(floor(vMatType + 0.5));

    if (mat == 0 || mat == 1) {
        // Textured architectural walls, crates, doors & metallic floor tiles
        baseCol *= (0.36 + 0.80 * texDiff);
    } else if (mat == 2) {
        // Wall-Run Chevron Runner Panel: combine diffuse texture + scrolling overlay via mix() (Lab 05!)
        vec2 scrollUV = vec2(TexCoord.x * 0.65 - uTime * 0.55, fract(TexCoord.y * 0.5));
        vec4 overlay = texture(texture3, scrollUV);
        baseCol = mix(baseCol * (0.45 + 0.70 * texDiff), overlay.rgb, overlay.a * 0.82);
        emissive = overlay.a * 0.62 + 0.14;
        specStrength = max(specStrength, 0.75);
    } else if (mat == 3) {
        // Climbable Half-Ledge / Mantle Grip Trim
        float diag = fract((vWorldPos.x + vWorldPos.z + vWorldPos.y) * 3.5);
        float stripe = smoothstep(0.42, 0.48, diag) * (1.0 - smoothstep(0.88, 0.94, diag));
        vec3 gripCol = vec3(1.0, 0.76, 0.12);
        baseCol = mix(vec3(0.14, 0.16, 0.20), gripCol, stripe * 0.88 + 0.12);
        emissive = 0.32;
    } else if (mat == 4) {
        // Emissive neon / terminal screen / beacon
        float scan = 0.90 + 0.10 * sin(vWorldPos.y * 45.0 - uTime * 6.0);
        baseCol *= scan;
        emissive = 1.05;
    } else if (mat == 5) {
        // Translucent containment glass / volumetric guard flashlight cone
        float fresnel = pow(1.0 - abs(dot(N, V)), 1.8);
        emissive = 0.85;
        outAlpha = clamp(uAlpha * (0.55 + 0.65 * fresnel), 0.04, 0.92);
    } else if (mat == 6) {
        // Subterranean Cryo-Coolant Chasm Hazard
        float w1 = sin(vWorldPos.x * 1.6 + uTime * 2.2) * cos(vWorldPos.z * 1.4 - uTime * 1.7);
        float w2 = sin((vWorldPos.x + vWorldPos.z) * 3.1 - uTime * 3.0);
        float foam = smoothstep(0.35, 0.85, w1 * 0.6 + w2 * 0.4);
        baseCol = mix(vec3(0.02, 0.26, 0.34), vec3(0.12, 0.95, 0.82), foam);
        emissive = 0.75 + 0.25 * foam;
    } else if (mat == 7) {
        // Loaded Wavefront .OBJ + .MTL model with diffuse & specular maps!
        baseCol = vColor * texDiff;
        emissive = 0.38;
    }

    // Hemisphere ambient + directional key light
    vec3 skyAmb = vec3(0.15, 0.18, 0.25) + vec3(0.10, 0.01, 0.01) * uAlertPulse;
    vec3 groundAmb = vec3(0.05, 0.06, 0.09);
    vec3 hemi = mix(groundAmb, skyAmb, N.y * 0.5 + 0.5);

    vec3 keyDir = normalize(vec3(0.32, 0.86, 0.28));
    float keyDiff = max(dot(N, keyDir), 0.0) * 0.28;

    float camDist = length(uCamPos - vWorldPos);
    float visorFill = clamp(1.0 - camDist / 9.5, 0.0, 1.0);
    visorFill = visorFill * visorFill * 0.22;

    vec3 totalLight = hemi + vec3(keyDiff + visorFill);
    float specMod = 0.12 + 0.65 * specStrength;

    // Dynamic facility point lights
    for (int i = 0; i < uNumPointLights; ++i) {
        vec3 lPos = uPointPosRad[i].xyz;
        float rad = uPointPosRad[i].w;
        vec3 toL = lPos - vWorldPos;
        float dist = length(toL);
        if (dist < rad) {
            vec3 L = toL / max(dist, 0.001);
            float atten = 1.0 - (dist / rad);
            atten = atten * atten;
            float diff = max(dot(N, L), 0.0);
            vec3 H = normalize(L + V);
            float spec = pow(max(dot(N, H), 0.0), 28.0) * specMod;
            totalLight += uPointColor[i] * (diff + spec) * atten;
        }
    }

    // Guard tactical flashlight spotlights (floor-bounded so beams don't bleed across zones)
    for (int i = 0; i < uNumSpotLights; ++i) {
        vec3 sPos = uSpotPosRange[i].xyz;
        float sRange = uSpotPosRange[i].w;
        vec3 toLight = sPos - vWorldPos;
        float dist = length(toLight);
        float yDiff = abs(sPos.y - vWorldPos.y);
        if (dist < sRange && yDiff < 3.4) {
            vec3 L = toLight / max(dist, 0.001);
            vec3 sDir = normalize(uSpotDirCos[i].xyz);
            float cutoffCos = uSpotDirCos[i].w;
            float theta = dot(-L, sDir);
            if (theta > cutoffCos) {
                float cone = smoothstep(cutoffCos, mix(cutoffCos, 1.0, 0.45), theta);
                float atten = 1.0 - (dist / sRange);
                atten = atten * atten * clamp(1.0 - yDiff / 3.4, 0.0, 1.0);
                float diff = max(dot(N, L), 0.15);
                vec3 H = normalize(L + V);
                float spec = pow(max(dot(N, H), 0.0), 32.0) * specMod;
                totalLight += uSpotColor[i] * (diff + spec) * cone * atten * 1.65;
            }
        }
    }

    vec3 lit = baseCol * mix(totalLight, vec3(1.15), clamp(emissive, 0.0, 1.0));
    if (emissive > 0.01) {
        lit += baseCol * emissive * 0.42;
    }

    // Subterranean atmospheric depth fog
    vec3 fogColor = vec3(0.035, 0.048, 0.072) + vec3(0.05, 0.005, 0.005) * uAlertPulse;
    float fogFactor = 1.0 - exp(-0.00055 * camDist * camDist);
    lit = mix(lit, fogColor, clamp(fogFactor, 0.0, 0.88));

    lit = lit / (lit + vec3(0.85));
    lit = pow(max(lit, vec3(0.0)), vec3(1.0 / 1.12));

    FragColor = vec4(lit, outAlpha);
}
