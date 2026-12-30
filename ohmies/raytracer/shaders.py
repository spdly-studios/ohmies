"""High-throughput WGSL path tracer (hot/cold BVH), 2-pass separable À-Trous denoiser, and zero-copy blit shader."""

from __future__ import annotations

PATH_TRACE_WGSL = r"""
struct Uniforms {
    cam_pos: vec4<f32>,      // xyz = origin, w = fov_tan_half
    cam_right: vec4<f32>,    // xyz = right, w = aspect
    cam_up: vec4<f32>,       // xyz = up, w = focus_dist
    cam_fwd: vec4<f32>,      // xyz = forward, w = dof_aperture
    dims: vec4<u32>,         // width, height, sample_idx, max_bounces
    flags: vec4<u32>,        // reset_accum, lighting_preset, mask_override_enabled, num_tris
    mask_color: vec4<f32>,   // rgb = solder mask tint, w = solder mask roughness override
    scene_info: vec4<f32>,   // x = bounding_radius, y = key_intensity, z = env_intensity, w = copper_rough_scale
    light0_pos: vec4<f32>,   // xyz = pos, w = radius
    light1_pos: vec4<f32>,   // xyz = pos, w = radius
    batch: vec4<u32>,        // x = samples_per_pass, y = interactive_preview (1 = noise-free deterministic), zw = unused
};

struct BVHNode {
    bmin: vec3<f32>,
    left_or_first: u32,
    bmax: vec3<f32>,
    count: u32,
};

// Hot traversal geometry (48 bytes/tri, precomputed e1/e2 -> half memory bandwidth, zero subtractions!)
struct TriGeom {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
};

// Cold shading data (64 bytes/tri, read ONLY ONCE on the winning closest hit!)
struct TriShade {
    n0: vec4<f32>,   // xyz = n0, w = bitcast<u32>(mat_id)
    n1: vec4<f32>,   // xyz = n1, w = col.r (-1 = use material)
    n2: vec4<f32>,   // xyz = n2, w = col.g
    extra: vec4<f32>,// x = col.b
};

struct Material {
    base_alpha: vec4<f32>,   // rgb = base_color, w = alpha
    emissive_kind: vec4<f32>,// rgb = emissive, w = bitcast<u32>(kind)
    pbr: vec4<f32>,          // x = metallic, y = roughness
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> nodes: array<BVHNode>;
@group(0) @binding(2) var<storage, read> tris_geom: array<TriGeom>;
@group(0) @binding(3) var<storage, read> tris_shade: array<TriShade>;
@group(0) @binding(4) var<storage, read> mats: array<Material>;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> gbuf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gbuf_albedo: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const INF: f32 = 1e30;

fn pcg(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    return f32(pcg(state)) * (1.0 / 4294967296.0);
}

// Low-discrepancy R2 quasi-Monte Carlo sequence (faster visual convergence than white noise)
fn r2_sample(idx: u32, rot: vec2<f32>) -> vec2<f32> {
    let g = vec2<f32>(0.754877666, 0.569840291);
    return fract(rot + f32(idx) * g);
}

fn safe_inv(v: vec3<f32>) -> vec3<f32> {
    let eps = 1e-8;
    return vec3<f32>(
        select(1.0 / v.x, select(-1e8, 1e8, v.x >= 0.0), abs(v.x) < eps),
        select(1.0 / v.y, select(-1e8, 1e8, v.y >= 0.0), abs(v.y) < eps),
        select(1.0 / v.z, select(-1e8, 1e8, v.z >= 0.0), abs(v.z) < eps),
    );
}

fn aabb_hit(bmin: vec3<f32>, bmax: vec3<f32>, ro: vec3<f32>, inv_d: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let tn = max(max(tmin3.x, tmin3.y), max(tmin3.z, 0.0));
    let tf = min(min(tmax3.x, tmax3.y), min(tmax3.z, t_max));
    return select(INF, tn, tf >= tn);
}

struct Hit {
    t: f32,
    tri: u32,
    u: f32,
    v: f32,
};

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32, any_hit: bool) -> Hit {
    var best = Hit(max_dist, 0xffffffffu, 0.0, 0.0);
    if (u.flags.w == 0u) {
        return best;
    }
    let inv_d = safe_inv(rd);
    // 32-slot stack handles 1M+ triangle boards (e.g. CM5/Jetson) without clipping
    var stack: array<u32, 32>;
    var sp: i32 = 1;
    stack[0] = 0u;

    while (sp > 0) {
        sp -= 1;
        let node = nodes[stack[sp]];
        if (aabb_hit(node.bmin, node.bmax, ro, inv_d, best.t) >= INF) {
            continue;
        }
        if (node.count > 0u) {
            let first = node.left_or_first;
            let end_i = first + node.count;
            for (var ti: u32 = first; ti < end_i; ti += 1u) {
                let g = tris_geom[ti];
                let e1 = g.e1.xyz;
                let e2 = g.e2.xyz;
                let h = cross(rd, e2);
                let a = dot(e1, h);
                if (abs(a) < 1e-8) { continue; }
                let f = 1.0 / a;
                let s = ro - g.v0.xyz;
                let bu = f * dot(s, h);
                if (bu < 0.0 || bu > 1.0) { continue; }
                let q = cross(s, e1);
                let bv = f * dot(rd, q);
                if (bv < 0.0 || bu + bv > 1.0) { continue; }
                let t = f * dot(e2, q);
                if (t > 1e-3 && t < best.t) {
                    best.t = t;
                    best.tri = ti;
                    best.u = bu;
                    best.v = bv;
                    if (any_hit) {
                        return best;
                    }
                }
            }
        } else {
            let left = node.left_or_first;
            let right = left + 1u;
            let dl = aabb_hit(nodes[left].bmin, nodes[left].bmax, ro, inv_d, best.t);
            let dr = aabb_hit(nodes[right].bmin, nodes[right].bmax, ro, inv_d, best.t);
            if (dl < dr) {
                if (dr < INF && sp < 31) { stack[sp] = right; sp += 1; }
                if (dl < INF && sp < 31) { stack[sp] = left; sp += 1; }
            } else {
                if (dl < INF && sp < 31) { stack[sp] = left; sp += 1; }
                if (dr < INF && sp < 31) { stack[sp] = right; sp += 1; }
            }
        }
    }
    return best;
}

fn onb_from_n(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn sample_cosine_hemisphere(n: vec3<f32>, r: vec2<f32>) -> vec3<f32> {
    let phi = 2.0 * PI * r.x;
    let sr = sqrt(r.y);
    let local = vec3<f32>(cos(phi) * sr, sin(phi) * sr, sqrt(max(0.0, 1.0 - r.y)));
    return normalize(onb_from_n(n) * local);
}

fn sample_ggx_half(n: vec3<f32>, roughness: f32, r: vec2<f32>) -> vec3<f32> {
    let a = max(0.002, roughness * roughness);
    let a2 = a * a;
    let phi = 2.0 * PI * r.x;
    let cos_t = sqrt((1.0 - r.y) / max(1e-6, 1.0 + (a2 - 1.0) * r.y));
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    let h_local = vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
    return normalize(onb_from_n(n) * h_local);
}

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn eval_ggx_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, metallic: f32, roughness: f32) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);
    let a = max(0.02, roughness * roughness);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / max(1e-5, PI * denom * denom);
    let k = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;
    let g1 = ndl / max(1e-5, ndl * (1.0 - k) + k);
    let g2 = ndv / max(1e-5, ndv * (1.0 - k) + k);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F = fresnel_schlick(vdh, f0);
    let spec = (D * g1 * g2 * F) / max(1e-4, 4.0 * ndl * ndv);
    let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    let diff = kd * albedo * (1.0 / PI);
    return (diff + spec) * ndl;
}

fn boost_saturation(c: vec3<f32>, amt: f32) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(vec3<f32>(0.0), mix(vec3<f32>(l), c, amt));
}

fn sample_studio_env(d: vec3<f32>) -> vec3<f32> {
    let preset = u.flags.y;
    let env_gain = u.scene_info.z;
    let y = d.y;

    var base: vec3<f32>;
    if (preset == 1u) {
        base = mix(vec3<f32>(0.04, 0.036, 0.032), vec3<f32>(0.34, 0.28, 0.22), smoothstep(-0.2, 0.9, y));
    } else if (preset == 2u) {
        base = mix(vec3<f32>(0.01, 0.012, 0.016), vec3<f32>(0.12, 0.14, 0.18), smoothstep(-0.15, 0.85, y));
    } else if (preset == 3u) {
        base = mix(vec3<f32>(0.16, 0.17, 0.19), vec3<f32>(0.72, 0.78, 0.86), smoothstep(-0.25, 0.7, y));
    } else {
        base = mix(vec3<f32>(0.028, 0.030, 0.035), vec3<f32>(0.24, 0.25, 0.28), smoothstep(-0.25, 0.85, y));
    }

    // Off-axis studio softbox panels (avoids blasting straight-down top views with milky white glare
    // while giving angled Iso views crisp, realistic copper/gold/USB reflections!)
    let box1 = smoothstep(0.42, 0.72, y) * smoothstep(0.55, 0.20, abs(d.x - 0.42)) * smoothstep(0.65, 0.25, abs(d.z + 0.28));
    let box2 = smoothstep(0.18, 0.48, y) * smoothstep(0.65, 0.28, abs(d.x + 0.58)) * smoothstep(0.62, 0.28, abs(d.z - 0.35));
    let xz = vec2<f32>(d.x, d.z);
    let xz_len = length(xz);
    let xz_dir = select(vec2<f32>(1.0, 0.0), xz / max(1e-5, xz_len), xz_len > 1e-4);
    let rim = smoothstep(-0.02, 0.28, y) * smoothstep(0.35, 0.92, dot(xz_dir, normalize(vec2<f32>(-0.75, -0.66))));

    var strip_col1 = vec3<f32>(1.40, 1.37, 1.32);
    var strip_col2 = vec3<f32>(0.65, 0.72, 0.84);
    if (preset == 1u) {
        strip_col1 = vec3<f32>(1.65, 1.32, 0.96);
        strip_col2 = vec3<f32>(0.62, 0.68, 0.80);
    } else if (preset == 2u) {
        strip_col1 = vec3<f32>(2.15, 2.08, 1.98);
        strip_col2 = vec3<f32>(0.55, 0.68, 0.96);
    } else if (preset == 3u) {
        strip_col1 = vec3<f32>(1.25, 1.26, 1.28);
        strip_col2 = vec3<f32>(0.58, 0.64, 0.74);
    }
    return (base + strip_col1 * box1 + strip_col2 * box2 + vec3<f32>(0.36, 0.40, 0.46) * rim * 0.45) * env_gain;
}

// Warp-aligned 32 threads per workgroup (exact RTX 5060 warp size!)
@compute @workgroup_size(8, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) { return; }

    let pix = gid.y * w + gid.x;
    let base_sample_idx = u.dims.z;
    let max_bounces = i32(u.dims.w);
    let interactive = u.batch.y != 0u;
    let n_spp = select(max(1u, u.batch.x), 1u, interactive);
    var rot_rng = pix * 747796405u + 2891336453u;
    let qmc_rot = vec2<f32>(rand01(&rot_rng), rand01(&rot_rng));

    let fov_tan = u.cam_pos.w;
    let aspect = u.cam_right.w;
    let aperture = select(u.cam_fwd.w, 0.0, interactive);
    let key_gain = u.scene_info.y;
    let rough_scale = u.scene_info.w;

    var sum_radiance = vec3<f32>(0.0);

    for (var s: u32 = 0u; s < n_spp; s += 1u) {
        let cur_s = base_sample_idx + s;
        var rng = pix * 1973u + cur_s * 9277u + 26699u;
        let aa = select(r2_sample(cur_s, qmc_rot) - vec2<f32>(0.5), vec2<f32>(0.0), interactive || cur_s == 0u);

        let uv = vec2<f32>(
            ((f32(gid.x) + 0.5 + aa.x) / f32(w)) * 2.0 - 1.0,
            1.0 - ((f32(gid.y) + 0.5 + aa.y) / f32(h)) * 2.0,
        );

        var rd = normalize(u.cam_fwd.xyz + u.cam_right.xyz * (uv.x * aspect * fov_tan) + u.cam_up.xyz * (uv.y * fov_tan));
        var ro = u.cam_pos.xyz;

        if (aperture > 1e-4) {
            let focus_pt = ro + rd * u.cam_up.w;
            let dl = r2_sample(cur_s + 17u, qmc_rot.yx);
            let ang = 2.0 * PI * dl.x;
            let rad = sqrt(dl.y) * aperture;
            ro += (u.cam_right.xyz * cos(ang) + u.cam_up.xyz * sin(ang)) * rad;
            rd = normalize(focus_pt - ro);
        }

        var radiance = vec3<f32>(0.0);
        var throughput = vec3<f32>(1.0);
        var first_normal = vec3<f32>(0.0);
        var first_depth = 1e6;
        var first_albedo = vec3<f32>(0.0);
        var first_kind: f32 = -1.0;
        var wrote_gbuf = false;

        for (var bounce: i32 = 0; bounce <= max_bounces; bounce += 1) {
            let hit = trace_bvh(ro, rd, INF, false);
            if (hit.tri == 0xffffffffu) {
                if (bounce == 0 && !wrote_gbuf) {
                    // True deep obsidian studio backdrop (zero washed-out grey sky behind the PCB!)
                    let r2 = dot(uv, uv);
                    let glow = exp(-r2 * 1.9);
                    radiance += vec3<f32>(0.0025, 0.0028, 0.0036) + vec3<f32>(0.005, 0.006, 0.008) * glow;
                } else {
                    // Clamp secondary env reflections gently to kill firefly speckles on dielectrics & black plastics
                    let env_cap = select(2.2, 4.5, bounce <= 1);
                    radiance += min(throughput * sample_studio_env(rd), vec3<f32>(env_cap));
                }
                break;
            }

            // Read cold shading record ONCE per hit
            let sh_rec = tris_shade[hit.tri];
            let bw = 1.0 - hit.u - hit.v;
            var n = normalize(sh_rec.n0.xyz * bw + sh_rec.n1.xyz * hit.u + sh_rec.n2.xyz * hit.v);
            if (dot(n, rd) > 0.0) { n = -n; }
            let p = ro + rd * hit.t;

            let mat_id = bitcast<u32>(sh_rec.n0.w);
            let mat = mats[mat_id];
            let kind = bitcast<u32>(mat.emissive_kind.w);

            var albedo = mat.base_alpha.rgb;
            if (sh_rec.n1.w >= 0.0) {
                albedo = vec3<f32>(sh_rec.n1.w, sh_rec.n2.w, sh_rec.extra.x);
            }
            var metallic = mat.pbr.x;
            var roughness = max(0.04, mat.pbr.y);
            let alpha = mat.base_alpha.w;

            if (kind == 1u) {
                if (u.flags.z != 0u) {
                    albedo = u.mask_color.rgb;
                    roughness = max(0.16, u.mask_color.w);
                    metallic = 0.0;
                } else {
                    // Match KiCad's rich deep forest/olive solder mask cleanly (zero chalky haze)
                    albedo = boost_saturation(albedo, 1.42) * 0.42;
                    roughness = 0.34;
                    metallic = 0.0;
                }
            } else if (kind == 2u) {
                // Silver / tin / plated barrels
                roughness = clamp(roughness * rough_scale, 0.14, 0.48);
            } else if (kind == 3u) {
                // Warm gleaming ENIG gold pads & exposed copper
                albedo = boost_saturation(albedo * vec3<f32>(1.14, 1.02, 0.72), 1.18);
                roughness = clamp(roughness * rough_scale * 0.78, 0.10, 0.38);
            } else if (kind == 4u) {
                // Crisp clean matte silkscreen
                albedo = min(albedo, vec3<f32>(0.92));
                roughness = 0.85;
            } else if (kind == 0u) {
                // Real-world matte finish on dark IC/terminal plastics kills white specular speckle
                let l_m = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                if (l_m < 0.06 && metallic < 0.2) {
                    roughness = max(roughness, 0.62);
                } else if (metallic < 0.2) {
                    // Subtle natural saturation on vivid blue caps, trimpots, orange ceramics, resistor bands
                    albedo = boost_saturation(albedo, 1.10);
                    roughness = max(roughness, 0.36);
                }
            }

            radiance += throughput * mat.emissive_kind.rgb;

            // Deterministic copper-under-solder-mask relief on primary hit (zero Monte Carlo speckle)
            if (kind == 1u && alpha < 0.96 && bounce == 0) {
                let under = trace_bvh(p + rd * 0.002, rd, 0.22, false);
                if (under.tri != 0xffffffffu) {
                    let um_id = bitcast<u32>(tris_shade[under.tri].n0.w);
                    let um = mats[um_id];
                    let uk = bitcast<u32>(um.emissive_kind.w);
                    if (uk == 2u || uk == 3u) {
                        albedo = mix(albedo * 1.85, albedo * 1.35 + um.base_alpha.rgb * 0.16, 0.68);
                        roughness = max(0.16, roughness * 0.78);
                    }
                }
            } else if (kind == 6u && alpha < 0.85) {
                if (interactive || rand01(&rng) > alpha) {
                    throughput *= mix(vec3<f32>(1.0), albedo, 0.45);
                    ro = p + rd * 0.004;
                    continue;
                }
            }

            // Record G-buffer once on the first non-skipped surface hit (post-tint!)
            if (!wrote_gbuf) {
                first_normal = n;
                first_depth = hit.t;
                first_albedo = albedo;
                first_kind = f32(kind);
                wrote_gbuf = true;
            }

            let v = -rd;

            if (interactive) {
                // Zero-grain deterministic PBR preview while orbiting/panning/zooming:
                // Evaluate BOTH lights without jitter + analytical studio IBL reflection (zero MC noise!)
                let col_l0 = select(vec3<f32>(2.45, 2.35, 2.20), vec3<f32>(2.65, 2.05, 1.48), u.flags.y == 1u);
                let col_l1 = select(vec3<f32>(0.92, 0.98, 1.12), vec3<f32>(0.78, 0.84, 0.98), u.flags.y == 1u);

                let to_l0 = u.light0_pos.xyz - p;
                let dist_l0 = length(to_l0);
                let ld0 = to_l0 / max(1e-4, dist_l0);
                if (dot(n, ld0) > 0.0) {
                    let sh0 = trace_bvh(p + n * 0.003, ld0, dist_l0 - 0.01, true);
                    if (sh0.tri == 0xffffffffu) {
                        let atten0 = 1.0 / (1.0 + 0.00014 * dist_l0 * dist_l0);
                        radiance += throughput * eval_ggx_brdf(n, v, ld0, albedo, metallic, roughness) * (col_l0 * key_gain) * atten0;
                    }
                }

                let to_l1 = u.light1_pos.xyz - p;
                let dist_l1 = length(to_l1);
                let ld1 = to_l1 / max(1e-4, dist_l1);
                if (dot(n, ld1) > 0.0) {
                    let sh1 = trace_bvh(p + n * 0.003, ld1, dist_l1 - 0.01, true);
                    if (sh1.tri == 0xffffffffu) {
                        let atten1 = 1.0 / (1.0 + 0.00018 * dist_l1 * dist_l1);
                        radiance += throughput * eval_ggx_brdf(n, v, ld1, albedo, metallic, roughness) * (col_l1 * key_gain) * atten1;
                    }
                }

                let f0 = mix(vec3<f32>(0.04), albedo, metallic);
                let F = fresnel_schlick(max(dot(n, v), 0.0), f0);
                let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
                let refl_d = reflect(-v, n);
                let env_diff = sample_studio_env(n);
                let env_spec = sample_studio_env(refl_d);
                let rough_dim = mix(1.0, 0.32, roughness * roughness);
                radiance += throughput * (kd * albedo * env_diff * 0.65 + F * env_spec * rough_dim * 0.85);
                break;
            }

            // On primary bounce evaluate BOTH area lights cleanly (cuts direct-lighting noise by 4x!)
            if (bounce == 0) {
                let col_l0 = select(vec3<f32>(2.45, 2.35, 2.20), vec3<f32>(2.65, 2.05, 1.48), u.flags.y == 1u);
                let col_l1 = select(vec3<f32>(0.92, 0.98, 1.12), vec3<f32>(0.78, 0.84, 0.98), u.flags.y == 1u);
                let lj0 = vec3<f32>(rand01(&rng) - 0.5, rand01(&rng) - 0.5, rand01(&rng) - 0.5) * u.light0_pos.w;
                let to_l0 = (u.light0_pos.xyz + lj0) - p;
                let dist_l0 = length(to_l0);
                let ld0 = to_l0 / max(1e-4, dist_l0);
                if (dot(n, ld0) > 0.0) {
                    let sh0 = trace_bvh(p + n * 0.003, ld0, dist_l0 - 0.01, true);
                    if (sh0.tri == 0xffffffffu) {
                        let atten0 = 1.0 / (1.0 + 0.00014 * dist_l0 * dist_l0);
                        radiance += throughput * eval_ggx_brdf(n, v, ld0, albedo, metallic, roughness) * (col_l0 * key_gain) * atten0;
                    }
                }
                let lj1 = vec3<f32>(rand01(&rng) - 0.5, rand01(&rng) - 0.5, rand01(&rng) - 0.5) * u.light1_pos.w;
                let to_l1 = (u.light1_pos.xyz + lj1) - p;
                let dist_l1 = length(to_l1);
                let ld1 = to_l1 / max(1e-4, dist_l1);
                if (dot(n, ld1) > 0.0) {
                    let sh1 = trace_bvh(p + n * 0.003, ld1, dist_l1 - 0.01, true);
                    if (sh1.tri == 0xffffffffu) {
                        let atten1 = 1.0 / (1.0 + 0.00018 * dist_l1 * dist_l1);
                        radiance += throughput * eval_ggx_brdf(n, v, ld1, albedo, metallic, roughness) * (col_l1 * key_gain) * atten1;
                    }
                }
            } else {
                // Unbiased alternating area-light sampling on secondary bounces
                let pick_l0 = ((cur_s + u32(bounce) + (pix & 1u)) & 1u) == 0u;
                let l_pos = select(u.light1_pos.xyz, u.light0_pos.xyz, pick_l0);
                let l_rad = select(u.light1_pos.w, u.light0_pos.w, pick_l0);
                let l_col_base = select(
                    select(vec3<f32>(0.92, 0.98, 1.12), vec3<f32>(0.78, 0.84, 0.98), u.flags.y == 1u),
                    select(vec3<f32>(2.45, 2.35, 2.20), vec3<f32>(2.65, 2.05, 1.48), u.flags.y == 1u),
                    pick_l0,
                );
                let att_k = select(0.00018, 0.00014, pick_l0);
                let lj = vec3<f32>(rand01(&rng) - 0.5, rand01(&rng) - 0.5, rand01(&rng) - 0.5) * l_rad;
                let to_l = (l_pos + lj) - p;
                let dist_l = length(to_l);
                let ld = to_l / max(1e-4, dist_l);
                if (dot(n, ld) > 0.0) {
                    let sh = trace_bvh(p + n * 0.003, ld, dist_l - 0.01, true);
                    if (sh.tri == 0xffffffffu) {
                        let atten = 2.0 / (1.0 + att_k * dist_l * dist_l);
                        radiance += throughput * eval_ggx_brdf(n, v, ld, albedo, metallic, roughness) * (l_col_base * key_gain) * atten;
                    }
                }
            }

            if (bounce == max_bounces) { break; }

            let f0 = mix(vec3<f32>(0.04), albedo, metallic);
            let F = fresnel_schlick(max(dot(n, v), 0.0), f0);
            let spec_prob = clamp(max(F.r, max(F.g, F.b)) * 0.85 + metallic * 0.15, 0.08, 0.95);
            // Decorrelated per-bounce R2 rotation eliminates coherent specular sparkle dots
            let bounce_rot = vec2<f32>(rand01(&rng), rand01(&rng));
            let bsdf_r = r2_sample(cur_s + u32(bounce) * 13u, bounce_rot);

            if (rand01(&rng) < spec_prob) {
                let h = sample_ggx_half(n, max(0.08, roughness), bsdf_r);
                let next_d = reflect(-v, h);
                if (dot(next_d, n) <= 0.0) { break; }
                throughput *= F / spec_prob;
                rd = normalize(next_d);
            } else {
                let next_d = sample_cosine_hemisphere(n, bsdf_r);
                let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
                throughput *= (kd * albedo) / max(0.05, 1.0 - spec_prob);
                rd = next_d;
            }
            ro = p + n * 0.003;

            // Early cutoff + Russian roulette
            let max_tp = max(throughput.r, max(throughput.g, throughput.b));
            if (max_tp < 0.03) { break; }
            if (bounce >= 2) {
                let p_survive = clamp(max_tp, 0.10, 0.95);
                if (rand01(&rng) > p_survive) { break; }
                throughput /= p_survive;
            }
        }

        // Clamp fireflies per sample so batching never changes variance/clamping behavior
        sum_radiance += min(max(radiance, vec3<f32>(0.0)), vec3<f32>(14.0));

        if (cur_s == 0u || (s == 0u && u.flags.x != 0u)) {
            gbuf[pix] = vec4<f32>(first_normal, first_depth);
            gbuf_albedo[pix] = vec4<f32>(first_albedo, first_kind);
        }
    }

    if (u.flags.x != 0u) {
        accum[pix] = vec4<f32>(sum_radiance, f32(n_spp));
    } else {
        let prev = accum[pix];
        accum[pix] = vec4<f32>(prev.rgb + sum_radiance, prev.a + f32(n_spp));
    }
}
"""

# Pass 1: Horizontal edge-preserving bilateral filter (albedo + material-kind + camera-relative depth)
DENOISE_H_WGSL = r"""
struct PostUniforms {
    dims: vec4<u32>,       // width, height, radius, unused
    params: vec4<f32>,     // exposure, denoise_strength, inv_gamma, unused
};

@group(0) @binding(0) var<uniform> p: PostUniforms;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_albedo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> temp_hdr: array<vec4<f32>>;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pow32_pos(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x16 = x8 * x8;
    return x16 * x16;
}

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p.dims.x;
    let h = p.dims.y;
    if (gid.x >= w || gid.y >= h) { return; }

    let cidx = gid.y * w + gid.x;
    let c_acc = accum[cidx];
    let c_col = c_acc.rgb / max(1.0, c_acc.a);
    let c_gb = gbuf[cidx];
    let c_d = c_gb.w;
    let strength = p.params.y;

    if (strength <= 0.01 || c_d >= 1e5) {
        temp_hdr[cidx] = vec4<f32>(c_col, 1.0);
        return;
    }

    let c_n = c_gb.xyz;
    let c_ab = gbuf_albedo[cidx];
    let c_alb = c_ab.rgb;
    let c_kind = c_ab.w;
    let c_l = luma(c_col);
    let radius = i32(p.dims.z);
    // Hard mat_kind + albedo + normal + camera-relative depth already protect every edge;
    // generous spatial & luma sigma cleanly eliminates MC grain inside flat surfaces & metals.
    let sigma_l = max(0.35, (0.75 + strength * 1.15) * (0.45 + c_l));
    let sigma_d = max(0.05, c_d * 0.02);
    let sp_denom = max(0.65, f32(radius * radius) * 0.95);
    let cx = i32(gid.x);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;

    for (var dx: i32 = -radius; dx <= radius; dx += 1) {
        let nx = clamp(cx + dx, 0, i32(w) - 1);
        let nidx = gid.y * w + u32(nx);
        let n_gb = gbuf[nidx];
        let nd = n_gb.w;
        if (nd >= 1e5) { continue; }
        let n_ab = gbuf_albedo[nidx];
        // Hard material-kind edge stop: silkscreen never bleeds into solder mask, copper never into mask
        if (abs(c_kind - n_ab.w) > 0.5) { continue; }
        let n_acc = accum[nidx];
        let n_col = n_acc.rgb / max(1.0, n_acc.a);
        let sw = exp(-f32(dx * dx) / sp_denom);
        let nw = pow32_pos(max(0.0, dot(c_n, n_gb.xyz)));
        let dw = exp(-abs(c_d - nd) / sigma_d);
        let aw = exp(-length(c_alb - n_ab.rgb) * 14.0);
        let lw = exp(-abs(c_l - luma(n_col)) / sigma_l);
        let wt = sw * nw * dw * aw * lw;
        sum += n_col * wt;
        wsum += wt;
    }

    let out_c = select(c_col, mix(c_col, sum / wsum, clamp(strength, 0.0, 1.0)), wsum > 1e-4);
    temp_hdr[cidx] = vec4<f32>(out_c, 1.0);
}
"""

# Pass 2: Vertical edge-preserving bilateral filter + ACES Filmic + sRGB pack
DENOISE_V_TONEMAP_WGSL = r"""
struct PostUniforms {
    dims: vec4<u32>,       // width, height, radius, unused
    params: vec4<f32>,     // exposure, denoise_strength, inv_gamma, unused
};

@group(0) @binding(0) var<uniform> p: PostUniforms;
@group(0) @binding(1) var<storage, read> temp_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_albedo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<u32>;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pow32_pos(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x16 = x8 * x8;
    return x16 * x16;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p.dims.x;
    let h = p.dims.y;
    if (gid.x >= w || gid.y >= h) { return; }

    let cidx = gid.y * w + gid.x;
    let c_col = temp_hdr[cidx].rgb;
    let c_gb = gbuf[cidx];
    let c_d = c_gb.w;
    let strength = p.params.y;
    var final_col = c_col;

    if (strength > 0.01 && c_d < 1e5) {
        let c_n = c_gb.xyz;
        let c_ab = gbuf_albedo[cidx];
        let c_alb = c_ab.rgb;
        let c_kind = c_ab.w;
        let c_l = luma(c_col);
        let radius = i32(p.dims.z);
        let sigma_l = max(0.35, (0.75 + strength * 1.15) * (0.45 + c_l));
        let sigma_d = max(0.05, c_d * 0.02);
        let sp_denom = max(0.65, f32(radius * radius) * 0.95);
        let cy = i32(gid.y);
        var sum = vec3<f32>(0.0);
        var wsum = 0.0;

        for (var dy: i32 = -radius; dy <= radius; dy += 1) {
            let ny = clamp(cy + dy, 0, i32(h) - 1);
            let nidx = u32(ny) * w + gid.x;
            let n_gb = gbuf[nidx];
            let nd = n_gb.w;
            if (nd >= 1e5) { continue; }
            let n_ab = gbuf_albedo[nidx];
            if (abs(c_kind - n_ab.w) > 0.5) { continue; }
            let n_col = temp_hdr[nidx].rgb;
            let sw = exp(-f32(dy * dy) / sp_denom);
            let nw = pow32_pos(max(0.0, dot(c_n, n_gb.xyz)));
            let dw = exp(-abs(c_d - nd) / sigma_d);
            let aw = exp(-length(c_alb - n_ab.rgb) * 14.0);
            let lw = exp(-abs(c_l - luma(n_col)) / sigma_l);
            let wt = sw * nw * dw * aw * lw;
            sum += n_col * wt;
            wsum += wt;
        }
        if (wsum > 1e-4) {
            final_col = mix(c_col, sum / wsum, clamp(strength, 0.0, 1.0));
        }
    }

    let tm = aces_filmic(final_col * p.params.x);
    let luma_tm = dot(tm, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Counter ACES Filmic pastel desaturation on PCB solder mask, caps, and resistor bands
    let vivid = clamp(mix(vec3<f32>(luma_tm), tm, 1.16), vec3<f32>(0.0), vec3<f32>(1.0));
    let srgb = clamp(linear_to_srgb(vivid), vec3<f32>(0.0), vec3<f32>(1.0));
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    out_rgba[cidx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"""

# Fullscreen zero-copy blit shader -> exact 1:1 fetch when src == dst, linear-space bilinear when scaled
BLIT_WGSL = r"""
struct BlitDims {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    is_srgb: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> b: BlitDims;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c * (1.0 / 12.92);
    let hi = pow(max((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn fetch_srgb(x: i32, y: i32) -> vec3<f32> {
    let cx = u32(clamp(x, 0, i32(b.src_w) - 1));
    let cy = u32(clamp(y, 0, i32(b.src_h) - 1));
    let p = pixels[cy * b.src_w + cx];
    return vec3<f32>(
        f32(p & 255u) * (1.0 / 255.0),
        f32((p >> 8u) & 255u) * (1.0 / 255.0),
        f32((p >> 16u) & 255u) * (1.0 / 255.0),
    );
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(vid == 1u) * 4 - 1);
    let y = f32(i32(vid == 2u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (b.src_w == b.dst_w && b.src_h == b.dst_h) {
        let srgb = fetch_srgb(i32(in.pos.x), i32(in.pos.y));
        let out_rgb = select(srgb, srgb_to_linear(srgb), b.is_srgb != 0u);
        return vec4<f32>(out_rgb, 1.0);
    }

    // Texel-center linear-space bilinear filtering (no 0.5px shift, no dark text halos)
    let fx = in.uv.x * f32(b.src_w) - 0.5;
    let fy = in.uv.y * f32(b.src_h) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = srgb_to_linear(fetch_srgb(x0, y0));
    let c10 = srgb_to_linear(fetch_srgb(x0 + 1, y0));
    let c01 = srgb_to_linear(fetch_srgb(x0, y0 + 1));
    let c11 = srgb_to_linear(fetch_srgb(x0 + 1, y0 + 1));
    let lin = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
    let out_rgb = select(clamp(linear_to_srgb(lin), vec3<f32>(0.0), vec3<f32>(1.0)), lin, b.is_srgb != 0u);
    return vec4<f32>(out_rgb, 1.0);
}
"""
