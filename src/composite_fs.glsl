
#version 330
uniform sampler2D u_cam;       // live frame (BGR)
uniform sampler2D u_plate;     // clean plate (BGR)
uniform sampler2D u_mask;      // r: live person mask, g: dilated mask
uniform float u_live_plate;
uniform sampler2D u_release;   // seconds at which each pixel turns into crows
uniform sampler2D u_birds;     // premultiplied crow + feather layer
uniform sampler2D u_noise;     // tiling noise (r: fbm, g: streaks)
uniform float u_tau;
uniform float u_ink_lead;
uniform float u_grade;
uniform float u_flash;
uniform float u_shake_x;
uniform float u_shake_y;
uniform float u_chroma;
uniform float u_time;
uniform vec2 u_res;
uniform vec4 u_eye[2];         // iris centre px (x, y), iris radius px, enabled
uniform vec4 u_lid[2];         // eye centre px (x, y), half width px, angle
uniform vec2 u_lid_h[2];       // upper, lower lid height px
uniform float u_eye_on;
uniform float u_eye_morph;
uniform float u_eye_spin;
in vec2 v_uv;
out vec4 f_color;

const float PI = 3.14159265;

vec3 cam(vec2 uv) { return texture(u_cam, uv).bgr; }

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Itachi-style eye pattern. p: iris-normalised coordinates (radius 1).
vec4 sharingan(vec2 p, float morph, float spin) {
    float r = length(p);
    float a = atan(p.y, p.x) + spin;
    vec2 nz = vec2(a * 6.0, r * 30.0);
    float fib = texture(u_noise, vec2(a / (2.0 * PI) * 3.0, r * 0.3)).r;
    vec3 red = mix(vec3(0.95, 0.06, 0.05), vec3(0.45, 0.0, 0.02), smoothstep(0.35, 1.0, r));
    red *= 0.82 + 0.35 * fib;
    float black = smoothstep(0.90, 0.95, r);                       // limbal ring
    // Three tomoe on the inner ring.
    float tomoe = 0.0;
    for (int k = 0; k < 3; k++) {
        float ang = float(k) * 2.0 * PI / 3.0;
        vec2 c = 0.55 * vec2(cos(ang - spin), sin(ang - spin));
        float head = 1.0 - smoothstep(0.13, 0.15, length(p - c));
        float da = mod(a - ang + PI * 0.1, 2.0 * PI);
        float tail = (1.0 - smoothstep(0.0, 0.02 + 0.10 * (1.0 - da / 0.9), abs(r - 0.55 - 0.08 * da)))
                     * step(da, 0.9);
        tomoe = max(tomoe, max(head, tail));
    }
    float ring = 1.0 - smoothstep(0.012, 0.03, abs(r - 0.55));
    float base = max(max(tomoe, ring * 0.85), 1.0 - smoothstep(0.17, 0.20, r));
    // Mangekyo: three swept, pointed pinwheel blades around a red core.
    float blades = 0.0;
    float t = clamp((r - 0.17) / 0.70, 0.0, 1.0);
    float aa = fwidth(a) * 1.5 + 0.012;
    for (int k = 0; k < 3; k++) {
        float ang = float(k) * 2.0 * PI / 3.0;
        float center = ang + 2.3 * t * t + 0.35 * t;
        float hw = 0.66 * pow(sin(PI * pow(t, 0.72)), 0.85) + 0.05 * (1.0 - t);
        float da = abs(mod(a - center + PI, 2.0 * PI) - PI);
        float inside = 1.0 - smoothstep(hw - aa, hw + aa, da);
        inside *= smoothstep(0.16, 0.175, r) * (1.0 - smoothstep(0.86, 0.88, r));
        blades = max(blades, inside);
    }
    float core = 1.0 - smoothstep(0.075, 0.095, r);
    float coreRing = 1.0 - smoothstep(0.012, 0.03, abs(r - 0.21));
    float mange = max(max(blades, core), coreRing);
    float pattern = mix(base, mange, morph);
    vec3 col = mix(red, vec3(0.02, 0.0, 0.0), clamp(pattern + black, 0.0, 1.0));
    float highlight = 1.0 - smoothstep(0.0, 0.16, length(p - vec2(-0.32, -0.36)));
    col += highlight * 0.55;
    return vec4(col, 1.0);
}

void main() {
    vec2 uv = v_uv;
    // Slight zoom so the burst shake never reveals the frame edge.
    uv = (uv - 0.5) * (1.0 - 0.02 * step(0.0001, abs(u_shake_x) + abs(u_shake_y))) + 0.5;
    uv += vec2(u_shake_x, u_shake_y);
    vec2 px = uv * u_res;

    vec3 live = cam(uv);
    vec2 mm = texture(u_mask, uv).rg;
    float m = mm.r;
    // Clean plate: live video wherever the person is not, so the room keeps
    // its real noise and lighting; the captured background fills the person.
    vec3 plate = mix(live, texture(u_plate, uv).bgr, u_live_plate > 0.5 ? mm.g : 1.0);
    float rel = texture(u_release, uv).r;
    vec4 nz = texture(u_noise, uv * vec2(u_res.x / u_res.y, 1.0) * 2.2);
    float d = rel - u_tau + (nz.r - 0.5) * 0.10;

    // Ink front: the body darkens into crow-black plumage just before it
    // tears into birds, spreading in feathery streaks.
    float ink = clamp(1.0 - d / u_ink_lead, 0.0, 1.0);
    ink *= smoothstep(0.0, 0.04, u_tau);
    float spread = smoothstep(0.0, 0.25, ink * 1.35 - nz.r * 0.9);
    // Overlapping feather scales (rows offset like real plumage).
    vec2 sp = px / (u_res.y * vec2(0.026, 0.036));
    sp.x += 0.5 * mod(floor(sp.y), 2.0);
    vec2 id = floor(sp);
    vec2 cell = fract(sp) - vec2(0.5, 0.1);
    float scale = length(cell * vec2(1.0, 0.7));
    float scallop = smoothstep(0.42, 0.66, scale);
    float rnd = fract(sin(dot(id, vec2(12.9898, 78.233))) * 43758.5453);
    float sheenv = pow(1.0 - clamp(scale, 0.0, 1.0), 2.5) * (0.4 + 0.6 * rnd);
    vec3 plumage = vec3(0.010, 0.011, 0.016) + live * 0.05;
    plumage += vec3(0.05, 0.065, 0.15) * sheenv * 0.8;
    plumage *= 1.0 - scallop * 0.35;
    vec3 body = mix(live, plumage, spread * 0.96);
    float keep = smoothstep(0.0, 0.05, d);
    // Torn edge: thin bright-dark rim where the tissue breaks apart.
    float rim = (1.0 - smoothstep(0.0, 0.05, abs(d - 0.02))) * step(0.3, m);
    body = mix(body, vec3(0.0), rim * 0.6);
    vec3 color = mix(plate, body, m * keep);

    // Sharingan on the real eyes, clipped by the eyelids, with a red bloom.
    if (u_eye_on > 0.001) {
        vec3 glow = vec3(0.0);
        for (int e = 0; e < 2; e++) {
            if (u_eye[e].w < 0.5) continue;
            vec2 rel_e = px - u_eye[e].xy;
            float ir = u_eye[e].z;
            vec2 q = px - u_lid[e].xy;
            float ca = cos(u_lid[e].w), sa = sin(u_lid[e].w);
            vec2 local = vec2(ca * q.x + sa * q.y, -sa * q.x + ca * q.y);
            float xn = clamp(local.x / max(u_lid[e].z, 1.0), -1.0, 1.0);
            float shape = 1.0 - xn * xn;
            float lidMask = smoothstep(-1.2, 1.2, u_lid_h[e].x * shape - (-local.y))
                          * smoothstep(-1.2, 1.2, u_lid_h[e].y * shape - local.y)
                          * step(abs(local.x / max(u_lid[e].z, 1.0)), 1.0);
            float irisMask = 1.0 - smoothstep(ir * 0.96, ir * 1.04, length(rel_e));
            float vis = keep * m;
            vec4 s = sharingan(rel_e / ir, u_eye_morph, u_eye_spin);
            color = mix(color, s.rgb, irisMask * lidMask * u_eye_on * vis);
            // Sclera turns faintly bloodshot.
            float sclera = lidMask * (1.0 - irisMask);
            color = mix(color, color * vec3(1.0, 0.78, 0.78), sclera * u_eye_on * 0.5 * vis);
            float g = exp(-pow(length(rel_e) / (ir * 1.9), 2.0));
            glow += vec3(1.0, 0.05, 0.03) * g * 0.30 * u_eye_on * vis;
        }
        color += glow;
    }

    // Genjutsu grade: cold, desaturated, crushed blacks, crimson vignette.
    float g = u_grade;
    float l = luma(color);
    color = mix(color, vec3(l) * vec3(0.92, 0.97, 1.06), 0.55 * g);
    color = mix(color, pow(max(color, 0.0), vec3(1.35)) * 1.12, g);
    vec2 cv = v_uv - 0.5;
    float vig = smoothstep(0.25, 0.85, length(cv * vec2(1.0, u_res.y / u_res.x) * 1.6));
    color *= 1.0 - vig * 0.55 * g;
    color += vec3(0.07, 0.0, 0.006) * vig * g;

    // Birds and feathers, with a hint of lens chromatic fringing at the burst.
    vec4 birds = texture(u_birds, uv);
    if (u_chroma > 0.0) {
        vec2 dir = (uv - 0.5) * u_chroma;
        birds.r = texture(u_birds, uv + dir).r;
        birds.b = texture(u_birds, uv - dir).b;
    }
    color = color * (1.0 - birds.a) + birds.rgb;

    // Tsukuyomi strobe: negative crimson world, black silhouettes.
    if (u_flash > 0.001) {
        float lf = luma(color);
        vec3 tsuk = mix(vec3(0.72, 0.02, 0.04), vec3(0.0), smoothstep(0.08, 0.55, lf));
        tsuk = mix(tsuk, vec3(0.0), birds.a);
        color = mix(color, tsuk, u_flash);
    }

    // Film grain keeps the CG layer married to webcam noise.
    float grain = fract(sin(dot(px + u_time * 61.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    color += grain * 0.022 * (0.4 + g);
    f_color = vec4(clamp(color, 0.0, 1.0).bgr, 1.0);
}
