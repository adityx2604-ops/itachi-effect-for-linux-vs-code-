
#version 330
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
in vec3 in_info;      // bone, material, side
in vec4 i_m0;
in vec4 i_m1;
in vec4 i_m2;
in vec4 i_m3;
in vec4 i_flap;       // shoulder, hand, sweep, tail
in vec4 i_tint;       // body colour the bird emerges from, emerge amount
in vec4 i_extra;      // eye glow, opacity, unused, unused

out vec3 v_pos;
out vec3 v_nrm;
out vec2 v_uv;
flat out float v_mat;
out vec4 v_tint;
out vec4 v_extra;

const vec3 SHOULDER = vec3(0.034, 0.028, 0.035);
const vec3 WRIST = vec3(0.235, 0.030, 0.030);
const vec3 TAIL_ROOT = vec3(0.0, 0.006, -0.125);

mat3 rotZ(float a) { float c = cos(a), s = sin(a); return mat3(c, s, 0., -s, c, 0., 0., 0., 1.); }
mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0., -s, 0., 1., 0., s, 0., c); }
mat3 rotX(float a) { float c = cos(a), s = sin(a); return mat3(1., 0., 0., 0., c, s, 0., -s, c); }

void main() {
    vec3 p = in_pos;
    vec3 n = in_nrm;
    int bone = int(in_info.x + 0.5);
    if (bone == 1 || bone == 2) {
        float side = in_info.z >= 0.0 ? 1.0 : -1.0;
        vec3 q = vec3(p.x * side, p.y, p.z);
        vec3 qn = vec3(n.x * side, n.y, n.z);
        if (bone == 2) {
            mat3 r2 = rotZ(i_flap.y) * rotY(i_flap.z);
            q = WRIST + r2 * (q - WRIST);
            qn = r2 * qn;
        }
        mat3 r1 = rotZ(i_flap.x) * rotY(i_flap.z * 0.35);
        q = SHOULDER + r1 * (q - SHOULDER);
        qn = r1 * qn;
        p = vec3(q.x * side, q.y, q.z);
        n = vec3(qn.x * side, qn.y, qn.z);
    } else if (bone == 5) {
        mat3 rt = rotX(i_flap.w);
        p = TAIL_ROOT + rt * (p - TAIL_ROOT);
        n = rt * n;
    }
    mat4 model = mat4(i_m0, i_m1, i_m2, i_m3);
    vec4 world = model * vec4(p, 1.0);
    v_pos = world.xyz;
    v_nrm = normalize(mat3(model) * n);
    v_uv = in_uv;
    v_mat = in_info.y;
    v_tint = i_tint;
    v_extra = i_extra;
    gl_Position = u_proj * world;
}
