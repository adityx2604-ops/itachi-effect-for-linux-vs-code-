
#version 330
uniform vec3 u_light_dir;
uniform vec3 u_light_col;
uniform vec3 u_sky;
uniform vec3 u_ground;
uniform sampler2D u_env;
uniform vec2 u_res;
uniform float u_sheen;

in vec3 v_pos;
in vec3 v_nrm;
in vec2 v_uv;
flat in float v_mat;
in vec4 v_tint;
in vec4 v_extra;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// Feather silhouette: narrow quill base, broad vane, rounded tip. Primaries
// get the crow's emarginated (narrowed) outer vane that makes the "fingers".
float featherAlpha(vec2 uv, int mat, out float shaft, out float barbs) {
    float u = uv.x;
    float s = uv.y;
    float hw = mix(0.18, 1.0, smoothstep(0.0, 0.22, u));
    float tip = clamp((u - 0.52) / 0.48, 0.0, 1.0);
    hw *= sqrt(max(0.0, 1.0 - tip * tip));
    if (mat == 2) {
        float e = smoothstep(0.42, 0.62, u);
        hw *= s < 0.0 ? mix(1.0, 0.42, e) : mix(1.0, 0.78, e);
    }
    // Ragged vane edge: barbs separate a little.
    float rag = hash(vec2(floor(u * 38.0), sign(s))) * 0.12 + 0.05 * sin(u * 90.0);
    hw *= 1.0 - rag * smoothstep(0.2, 0.9, u);
    float edge = hw - abs(s);
    float aa = max(fwidth(s) * 1.2, 1e-4);
    float alpha = smoothstep(-aa, aa, edge);
    // Downy, semi-transparent base of the vane.
    float down = smoothstep(0.0, 0.25, u);
    alpha *= mix(0.35 + 0.4 * hash(floor(uv * vec2(60.0, 9.0))), 1.0, down);
    shaft = 1.0 - smoothstep(0.0, 0.07, abs(s));
    barbs = 0.5 + 0.5 * sin((u * 70.0 + abs(s) * 26.0) * 3.14159);
    return alpha;
}

void main() {
    int mat = int(v_mat + 0.5);
    float alpha = 1.0;
    float shaft = 0.0;
    float barbs = 0.5;
    vec3 albedo = vec3(0.016, 0.017, 0.022);
    float gloss = 0.85;
    float shine = 36.0;
    vec3 emissive = vec3(0.0);

    vec3 N = normalize(v_nrm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(-v_pos);
    vec3 L = normalize(u_light_dir);

    if (mat == 1 || mat == 2) {
        alpha = featherAlpha(v_uv, mat, shaft, barbs);
        if (alpha < 0.01) discard;
        albedo = mix(albedo, vec3(0.055, 0.056, 0.062), shaft * 0.8);
        // Barbs tilt the micro-normal for anisotropic sheen bands.
        N = normalize(N + (barbs - 0.5) * 0.22 * cross(N, vec3(0.0, 0.0, 1.0)));
        gloss = 0.75;
        shine = 22.0;
    } else if (mat == 3) {
        albedo = vec3(0.028, 0.027, 0.03);
        gloss = 1.0;
        shine = 70.0;
    } else if (mat == 4) {
        albedo = vec3(0.004);
        gloss = 1.6;
        shine = 140.0;
        // Sharingan crow: a red glowing eye on the hero birds.
        emissive = vec3(1.0, 0.04, 0.02) * v_extra.x * 3.0;
    } else {
        // Body plumage: fine scalloped feather texture.
        float scallop = hash(floor(v_uv * vec2(46.0, 30.0)));
        albedo *= 0.8 + 0.45 * scallop;
    }

    float ndl = dot(N, L);
    float diffuse = clamp(ndl * 0.6 + 0.4, 0.0, 1.0);      // wrapped (soft) light
    vec3 hemi = mix(u_ground, u_sky, N.y * 0.5 + 0.5);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), shine) * gloss;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    // Corvid iridescence: blue-violet that shifts to green-blue at grazing.
    vec3 irid = mix(vec3(0.22, 0.30, 0.78), vec3(0.36, 0.22, 0.70), fres);
    irid = mix(irid, vec3(0.15, 0.42, 0.55), clamp(N.x * 0.5 + 0.5, 0.0, 1.0) * 0.35);
    vec2 suv = gl_FragCoord.xy / u_res + N.xy * vec2(0.18, 0.18);
    vec3 env = texture(u_env, clamp(suv, 0.0, 1.0)).rgb;

    vec3 color = albedo * (diffuse * u_light_col + hemi * 0.6);
    color += spec * u_light_col * irid * 0.32 * u_sheen;
    color += env * fres * gloss * 0.16 * mix(vec3(1.0), irid * 1.4, 0.5);
    color += emissive;

    // Birds peel off the body still wearing its colours for a few frames.
    color = mix(color, v_tint.rgb * (0.55 + 0.45 * diffuse), v_tint.a);

    float opacity = v_extra.y * alpha;
    f_color = vec4(color * opacity, opacity);
}
