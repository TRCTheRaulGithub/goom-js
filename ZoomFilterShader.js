#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_prevFrame;
uniform vec2 u_resolution;
uniform vec2 u_middle;        // Normalizado [0.0, 1.0] (padrão 0.5, 0.5)
uniform int u_mode;           // 0: NORMAL, 1: WAVE, 2: CRYSTAL_BALL, 3: SCRUNCH, 4: AMULETTE, 5: SPEEDWAY
uniform float u_generalSpeed; // (vitesse - 128.0) / 128.0 (invertido se reverse == 1)
uniform float u_hPlaneEffect;
uniform float u_vPlaneEffect;
uniform int u_hypercosEffect;
uniform int u_noisify;
uniform float u_time;

// Hash pseudo-aleatório rápido para o modo noisify
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    float aspect = u_resolution.x / u_resolution.y;
    // Coordenadas normalizadas centradas em u_middle (equivalente a X, Y em filters.c)
    vec2 pos = (v_uv - u_middle) * 2.0;
    pos.y /= aspect;

    float sq_dist = dot(pos, pos);
    float coefVitesse = (1.0 + u_generalSpeed) / 50.0;

    // Modos centralizados idênticos ao switch(data->theMode) de filters.c
    if (u_mode == 2) {        // CRYSTAL_BALL_MODE
        coefVitesse -= (sq_dist - 0.3) / 15.0;
    } else if (u_mode == 4) { // AMULETTE_MODE
        coefVitesse += sq_dist * 3.5;
    } else if (u_mode == 1) { // WAVE_MODE
        coefVitesse += sin(sq_dist * 20.0) / 100.0;
    } else if (u_mode == 3) { // SCRUNCH_MODE
        coefVitesse += sq_dist / 10.0;
    } else if (u_mode == 5) { // SPEEDWAY_MODE
        coefVitesse *= 4.0 * pos.y;
    }

    coefVitesse = clamp(coefVitesse, -2.01, 2.01);
    vec2 vec = coefVitesse * pos;

    // Efeitos adicionais (Add-ons)
    if (u_noisify > 0) {
        vec2 rnd = vec2(hash21(v_uv + u_time), hash21(v_uv - u_time)) - 0.5;
        vec += rnd / 50.0;
    }

    if (u_hypercosEffect > 0) {
        vec.x += sin(pos.y * 10.0) / 120.0;
        vec.y += sin(pos.x * 10.0) / 120.0;
    }

    if (u_hPlaneEffect != 0.0) {
        vec.x += pos.y * 0.0025 * u_hPlaneEffect;
    }

    if (u_vPlaneEffect != 0.0) {
        vec.y += pos.x * 0.0025 * u_vPlaneEffect;
    }

    // Deslocamento reverso no UV (equivalente a X - vector.x)
    vec2 samplePos = pos - vec;
    samplePos.y *= aspect;
    vec2 sampleUV = (samplePos * 0.5) + u_middle;

    // Decaimento sutil do Goom (-5/256 por canal em c_zoom)
    vec4 prev = texture(u_prevFrame, sampleUV);
    vec3 decayed = max(prev.rgb - (3.5 / 255.0), 0.0);

    fragColor = vec4(decayed, 1.0);
}
