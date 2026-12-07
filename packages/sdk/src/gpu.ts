/**
 * Maya's WebGPU executor, run in the host worker. Dense weights stream straight from storage
 * into VRAM (zero engine RAM, transparently row-sharded across buffers past maxBufferSize);
 * hot routed experts promote from RAM into VRAM. Kernels decode every weight format straight
 * from its stored bytes using multi-row vectorized workgroups, LUT E4M3 / bitshift E8M0,
 * subgroup reductions when available, and cached dynamic-offset bind groups.
 */
import { refreshBuffer } from "./abi.ts";
import { op, type Op } from "./mailbox.ts";
import type { GpuInfo } from "./protocol.ts";
import type { Reader } from "./sources.ts";

/** quant.DType ids with a GPU kernel. */
const dtypes = {
  f32: 0,
  f16: 1,
  q4_0: 2,
  q8_0: 8,
  q2_k: 10,
  q3_k: 11,
  q4_k: 12,
  q5_k: 13,
  q6_k: 14,
  iq2_xxs: 16,
  iq2_xs: 17,
  iq3_xxs: 18,
  iq1_s: 19,
  iq4_nl: 20,
  iq3_s: 21,
  iq2_s: 22,
  iq4_xs: 23,
  iq1_m: 29,
  bf16: 30,
  mx4: 0x100,
  nv4: 0x101,
  mx8: 0x102,
  f8b: 0x103,
  f8be: 0x104,
  f8be32: 0x105,
} as const;

const supported = new Set<number>(Object.values(dtypes));

/** Dtypes that decode through the IQ lattices: binding 1 holds the engine's grid buffer (Job.aux). */
const gridDtypes = new Set<number>([
  dtypes.iq2_xxs,
  dtypes.iq2_xs,
  dtypes.iq2_s,
  dtypes.iq3_xxs,
  dtypes.iq3_s,
  dtypes.iq1_s,
  dtypes.iq1_m,
]);

/** WGSL for weight (row, row base byte, column) of each dtype (generic fallback & matvecT). */
function decoder(dt: number): string {
  switch (dt) {
    case dtypes.f32:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { _ = r; return bitcast<f32>(W[(rb >> 2u) + c]); }`;
    case dtypes.f16:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { _ = r; return f16at(rb + 2u * c); }`;
    case dtypes.bf16:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { _ = r; return bitcast<f32>(u16at(rb + 2u * c) << 16u); }`;
    case dtypes.q8_0:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 32u) * 34u;
        return f16at(b) * f32(i8at(b + 2u + c % 32u));
      }`;
    case dtypes.q4_0:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 32u) * 18u;
        let j = c % 32u;
        let q = (u8at(b + 2u + j % 16u) >> (4u * (j / 16u))) & 15u;
        return f16at(b) * (f32(q) - 8.0);
      }`;
    case dtypes.q4_k:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 144u;
        let j = c % 256u;
        let is = j / 32u;
        var sc: u32; var m: u32;
        if (is < 4u) { sc = u8at(b + 4u + is) & 63u; m = u8at(b + 8u + is) & 63u; }
        else { sc = (u8at(b + 8u + is) & 15u) | ((u8at(b + is) >> 6u) << 4u); m = (u8at(b + 8u + is) >> 4u) | ((u8at(b + 4u + is) >> 6u) << 4u); }
        let q = (u8at(b + 16u + 32u * (is / 2u) + j % 32u) >> (4u * (is % 2u))) & 15u;
        return f16at(b) * f32(sc) * f32(q) - f16at(b + 2u) * f32(m);
      }`;
    case dtypes.q6_k:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 210u;
        let j = c % 256u;
        let n = j / 128u; let jj = j % 128u; let qd = jj / 32u; let l = jj % 32u;
        let ql = u8at(b + n * 64u + l + 32u * (qd % 2u));
        let lo = select(ql & 15u, ql >> 4u, qd >= 2u);
        let hi = (u8at(b + 128u + n * 32u + l) >> (2u * qd)) & 3u;
        let sc = f32(i8at(b + 192u + n * 8u + l / 16u + 2u * qd));
        return f16at(b + 208u) * sc * (f32(lo | (hi << 4u)) - 32.0);
      }`;
    // The K and IQ formats below mirror engines/core/src/quant.zig dequantBlock element by element.
    case dtypes.q2_k:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 84u;
        let j = c % 256u;
        let sc = u8at(b + j / 16u);
        let q = (u8at(b + 16u + 32u * (j / 128u) + j % 32u) >> (2u * ((j % 128u) / 32u))) & 3u;
        return f16at(b + 80u) * f32(sc & 15u) * f32(q) - f16at(b + 82u) * f32(sc >> 4u);
      }`;
    case dtypes.q3_k:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 110u;
        let j = c % 256u;
        let is = j / 16u; let i = is % 4u; let grp = is / 4u; let r32 = j % 32u;
        let lo4 = (u8at(b + 96u + (grp % 2u) * 4u + i) >> (4u * (grp / 2u))) & 15u;
        let hi2 = (u8at(b + 104u + i) >> (2u * grp)) & 3u;
        let sc = i32(lo4 | (hi2 << 4u)) - 32;
        let qv = i32((u8at(b + 32u + 32u * (j / 128u) + r32) >> (2u * ((j % 128u) / 32u))) & 3u);
        let hv = select(4, 0, (u8at(b + r32) & (1u << (4u * (j / 128u) + (j % 128u) / 32u))) != 0u);
        return f16at(b + 108u) * f32(sc * (qv - hv));
      }`;
    case dtypes.q5_k:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 176u;
        let j = c % 256u;
        let is = j / 32u;
        var sc: u32; var m: u32;
        if (is < 4u) { sc = u8at(b + 4u + is) & 63u; m = u8at(b + 8u + is) & 63u; }
        else { sc = (u8at(b + 8u + is) & 15u) | ((u8at(b + is) >> 6u) << 4u); m = (u8at(b + 8u + is) >> 4u) | ((u8at(b + 4u + is) >> 6u) << 4u); }
        let q = ((u8at(b + 48u + 32u * (is / 2u) + j % 32u) >> (4u * (is % 2u))) & 15u) | (((u8at(b + 16u + j % 32u) >> is) & 1u) << 4u);
        return f16at(b) * f32(sc) * f32(q) - f16at(b + 2u) * f32(m);
      }`;
    case dtypes.iq2_xxs:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 66u;
        let j = c % 256u; let ib = j / 32u; let l = (j % 32u) / 8u; let k = j % 8u;
        let a1 = u32at(b + 6u + 8u * ib);
        let db = f16at(b) * (0.5 + f32(a1 >> 28u)) * 0.25;
        let g = s8at(G2XXS + 8u * u8at(b + 2u + 8u * ib + l) + k);
        return db * f32(g) * sgn(ksign((a1 >> (7u * l)) & 127u), k);
      }`;
    case dtypes.iq2_xs:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 74u;
        let j = c % 256u; let ib = j / 32u; let l = (j % 32u) / 8u; let k = j % 8u;
        let q = u16at(b + 2u + 8u * ib + 2u * l);
        let db = f16at(b) * (0.5 + f32((u8at(b + 66u + ib) >> (4u * (l / 2u))) & 15u)) * 0.25;
        let g = s8at(G2XS + 8u * (q & 511u) + k);
        return db * f32(g) * sgn(ksign(q >> 9u), k);
      }`;
    case dtypes.iq2_s:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 82u;
        let j = c % 256u; let ib = j / 32u; let l = (j % 32u) / 8u; let k = j % 8u;
        let gi = 4u * ib + l;
        let idx = u8at(b + 2u + gi) | ((u8at(b + 66u + ib) << (8u - 2u * l)) & 0x300u);
        let db = f16at(b) * (0.5 + f32((u8at(b + 74u + ib) >> (4u * (l / 2u))) & 15u)) * 0.25;
        let g = s8at(G2S + 8u * idx + k);
        return db * f32(g) * sgn(u8at(b + 34u + gi), k);
      }`;
    case dtypes.iq3_xxs:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 98u;
        let j = c % 256u; let ib = j / 32u; let l = (j % 32u) / 8u; let k = j % 8u;
        let a = u32at(b + 66u + 4u * ib);
        let db = f16at(b) * (0.5 + f32(a >> 28u)) * 0.5;
        let g = s8at(G3XXS + 4u * u8at(b + 2u + 8u * ib + 2u * l + k / 4u) + k % 4u);
        return db * f32(g) * sgn(ksign((a >> (7u * l)) & 127u), k);
      }`;
    case dtypes.iq3_s:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 110u;
        let j = c % 256u; let ib = j / 32u; let gi = j / 4u;
        let sc = (u8at(b + 106u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        let idx = u8at(b + 2u + gi) | (((u8at(b + 66u + ib) >> (gi % 8u)) & 1u) << 8u);
        let g = s8at(G3S + 4u * idx + j % 4u);
        return f16at(b) * f32(1u + 2u * sc) * f32(g) * sgn(u8at(b + 74u + j / 8u), j % 8u);
      }`;
    case dtypes.iq1_s:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 50u;
        let j = c % 256u; let ib = j / 32u; let l = (j % 32u) / 8u;
        let qh = u16at(b + 34u + 2u * ib);
        let dl = f16at(b) * f32(2u * ((qh >> 12u) & 7u) + 1u);
        let delta = select(0.125, -0.125, (qh & 0x8000u) != 0u);
        let idx = u8at(b + 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8u);
        return dl * (f32(t8i(G1S + 8u * idx + j % 8u)) + delta);
      }`;
    case dtypes.iq1_m:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 56u;
        let j = c % 256u; let si = j / 16u; let gg = (j % 16u) / 8u; let kq = 2u * si + gg;
        let dbits = (u16at(b + 48u) >> 12u) | ((u16at(b + 50u) >> 8u) & 0xf0u) | ((u16at(b + 52u) >> 4u) & 0xf00u) | (u16at(b + 54u) & 0xf000u);
        let s3 = (u16at(b + 48u + 2u * (si / 4u)) >> (3u * (si % 4u))) & 7u;
        let nib = (u8at(b + 32u + si) >> (4u * gg)) & 15u;
        let idx = u8at(b + kq) | ((nib & 7u) << 8u);
        let delta = select(0.125, -0.125, (nib & 8u) != 0u);
        return unpack2x16float(dbits).x * f32(2u * s3 + 1u) * (f32(t8i(G1S + 8u * idx + j % 8u)) + delta);
      }`;
    case dtypes.iq4_nl:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 32u) * 18u;
        let j = c % 32u;
        return f16at(b) * IQ4NL[(u8at(b + 2u + j % 16u) >> (4u * (j / 16u))) & 15u];
      }`;
    case dtypes.iq4_xs:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        _ = r;
        let b = rb + (c / 256u) * 136u;
        let j = c % 256u; let ib = j / 32u; let jj = j % 32u;
        let lo = (u8at(b + 4u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        let hi = (u16at(b + 2u) >> (2u * ib)) & 3u;
        let q = (u8at(b + 8u + 16u * ib + jj % 16u) >> (4u * (jj / 16u))) & 15u;
        return f16at(b) * (f32(lo | (hi << 4u)) - 32.0) * IQ4NL[q];
      }`;
    case dtypes.mx4:
    case dtypes.nv4: {
      const scale = dt === dtypes.nv4 ? "e4m3(s8at(sb + c / 16u))" : "e8m0(s8at(sb + c / 32u))";
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 {
        let sb = srow(r);
        let q = (u8at(rb + c / 2u) >> (4u * (c % 2u))) & 15u;
        return E2M1[q] * ${scale};
      }`;
    }
    case dtypes.mx8:
    case dtypes.f8be32:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { return e4m3(u8at(rb + c)) * e8m0(s8at(srow(r) + c / 32u)); }`;
    case dtypes.f8b:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { return e4m3(u8at(rb + c)) * bitcast<f32>(S[(srow(r) >> 2u) + c / 128u]); }`;
    case dtypes.f8be:
      return `fn wv(r: u32, rb: u32, c: u32) -> f32 { return e4m3(u8at(rb + c)) * e8m0(s8at(srow(r) + c / 128u)); }`;
  }
  throw new Error(`no GPU kernel for dtype ${dt}`);
}

const common = /* wgsl */ `
struct P { rows: u32, cols: u32, row_bytes: u32, data_base: u32, scale_row_bytes: u32, scale_base: u32, scale_row_div: u32, row0: u32, factor: f32, transposed: u32, x_off: u32, y_off: u32 };
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<private> E2M1: array<f32, 16> = array<f32, 16>(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0);
fn u8at(a: u32) -> u32 { return (W[a >> 2u] >> (8u * (a & 3u))) & 255u; }
fn i8at(a: u32) -> i32 { return (i32(u8at(a)) << 24u) >> 24u; }
fn u16at(a: u32) -> u32 { return u8at(a) | (u8at(a + 1u) << 8u); }
fn f16at(a: u32) -> f32 { return unpack2x16float(u16at(a)).x; }
fn s8at(a: u32) -> u32 { return (S[a >> 2u] >> (8u * (a & 3u))) & 255u; }
fn u32at(a: u32) -> u32 { return u16at(a) | (u16at(a + 2u) << 16u); }
// IQ lattices in S (engine gpu.grid_bytes): grid byte offsets.
const G2XXS = 0u;
const G2XS = 2048u;
const G2S = 6144u;
const G3XXS = 14336u;
const G3S = 15360u;
const G1S = 17408u;
fn t8i(a: u32) -> i32 { return (i32(s8at(a)) << 24u) >> 24u; }
/// ksigns_iq2xs: the 7 stored sign bits plus an eighth that makes the count even.
fn ksign(i: u32) -> u32 { return i | ((countOneBits(i) & 1u) << 7u); }
fn sgn(s: u32, k: u32) -> f32 { return select(1.0, -1.0, ((s >> k) & 1u) != 0u); }
/// Unaligned 4-byte load in W: two word reads, one when aligned.
fn w32at(a: u32) -> u32 {
  let i = a >> 2u;
  let sh = 8u * (a & 3u);
  if (sh == 0u) { return W[i]; }
  return (W[i] >> sh) | (W[i + 1u] << (32u - sh));
}
/// Four unsigned bytes in v times X[xo..xo + 4], negated by sign bits s (low 4).
fn dot4s(v: u32, s: u32, xo: u32) -> f32 {
  return f32(v & 255u) * select(X[xo], -X[xo], (s & 1u) != 0u)
       + f32((v >> 8u) & 255u) * select(X[xo + 1u], -X[xo + 1u], (s & 2u) != 0u)
       + f32((v >> 16u) & 255u) * select(X[xo + 2u], -X[xo + 2u], (s & 4u) != 0u)
       + f32(v >> 24u) * select(X[xo + 3u], -X[xo + 3u], (s & 8u) != 0u);
}
/// Four signed bytes in v times X[xo..xo + 4].
fn dot4i(v: u32, xo: u32) -> f32 {
  return f32(i32(v << 24u) >> 24u) * X[xo] + f32(i32(v << 16u) >> 24u) * X[xo + 1u]
       + f32(i32(v << 8u) >> 24u) * X[xo + 2u] + f32(i32(v) >> 24u) * X[xo + 3u];
}
/// Four unsigned bytes in v times X[xo..xo + 4].
fn dot4u(v: u32, xo: u32) -> f32 {
  return f32(v & 255u) * X[xo] + f32((v >> 8u) & 255u) * X[xo + 1u]
       + f32((v >> 16u) & 255u) * X[xo + 2u] + f32(v >> 24u) * X[xo + 3u];
}
/// IQ4_NL values for the low nibbles in v times X[xo..xo + 4].
fn dot4nl(v: u32, xo: u32) -> f32 {
  return IQ4NL[v & 15u] * X[xo] + IQ4NL[(v >> 8u) & 15u] * X[xo + 1u]
       + IQ4NL[(v >> 16u) & 15u] * X[xo + 2u] + IQ4NL[(v >> 24u) & 15u] * X[xo + 3u];
}
fn sum4(xo: u32) -> f32 { return X[xo] + X[xo + 1u] + X[xo + 2u] + X[xo + 3u]; }
/// Q3_K 6-bit scale number \`is\` (0..15) for the block at b.
fn q3scale(b: u32, is: u32) -> f32 {
  let i = is % 4u;
  let grp = is / 4u;
  let lo4 = (u8at(b + 96u + (grp % 2u) * 4u + i) >> (4u * (grp / 2u))) & 15u;
  let hi2 = (u8at(b + 104u + i) >> (2u * grp)) & 3u;
  return f32(i32(lo4 | (hi2 << 4u)) - 32);
}
/// Q4_K and Q5_K 6-bit scale and min for sub-block \`is\` (scales at b + 4).
fn kscale(b: u32, is: u32) -> vec2f {
  if (is < 4u) { return vec2f(f32(u8at(b + 4u + is) & 63u), f32(u8at(b + 8u + is) & 63u)); }
  return vec2f(f32((u8at(b + 8u + is) & 15u) | ((u8at(b + is) >> 6u) << 4u)),
               f32((u8at(b + 8u + is) >> 4u) | ((u8at(b + 4u + is) >> 6u) << 4u)));
}
var<private> IQ4NL: array<f32, 16> = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
fn srow(r: u32) -> u32 { return p.scale_base + ((p.row0 + r) / p.scale_row_div) * p.scale_row_bytes; }
fn e8m0(e: u32) -> f32 { return bitcast<f32>(select(select(e << 23u, 0x00400000u, e == 0u), 0u, e == 255u)); }
fn e4m3(b: u32) -> f32 {
  let u = b & 127u;
  let e = u >> 3u;
  let m = u & 7u;
  let mag = select(bitcast<f32>(((e + 120u) << 23u) | (m << 20u)), f32(m) * 0.001953125, e == 0u);
  let v = select(mag, -mag, (b & 128u) != 0u);
  return select(v, 0.0, u == 127u);
}
fn dot4u8(v: u32, xo: u32) -> f32 {
  return e4m3(v & 255u) * X[xo] + e4m3((v >> 8u) & 255u) * X[xo + 1u] + e4m3((v >> 16u) & 255u) * X[xo + 2u] + e4m3(v >> 24u) * X[xo + 3u];
}
fn dot8fp4(v: u32, xo: u32) -> f32 {
  return E2M1[v & 15u] * X[xo] + E2M1[(v >> 4u) & 15u] * X[xo + 1u]
       + E2M1[(v >> 8u) & 15u] * X[xo + 2u] + E2M1[(v >> 12u) & 15u] * X[xo + 3u]
       + E2M1[(v >> 16u) & 15u] * X[xo + 4u] + E2M1[(v >> 20u) & 15u] * X[xo + 5u]
       + E2M1[(v >> 24u) & 15u] * X[xo + 6u] + E2M1[v >> 28u] * X[xo + 7u];
}
`;

interface WideSpec {
  /** Columns processed per thread iteration. */
  n: number;
  /** True when W rows must be 4-byte aligned (word-wide loads). */
  wordAligned: boolean;
  body: string;
}

function fp8Wide(scale: string): WideSpec {
  return {
    n: 16,
    wordAligned: true,
    body: `let i = rw + 4u * k;
      let sc = ${scale};
      acc += (dot4u8(W[i], xo) + dot4u8(W[i + 1u], xo + 4u) + dot4u8(W[i + 2u], xo + 8u) + dot4u8(W[i + 3u], xo + 12u)) * sc;`,
  };
}

/**
 * Vectorized inner loops for every high-volume weight format: one thread processes 4..32
 * columns per step (loading scales once per 16/32 weights instead of per element), and 4 rows
 * share a workgroup so `X` stays hot in L1.
 */
function wide(dt: number): WideSpec | null {
  switch (dt) {
    case dtypes.f32:
      return {
        n: 4,
        wordAligned: true,
        body: `let i = rw + 4u * k;
          acc += bitcast<f32>(W[i]) * X[xo] + bitcast<f32>(W[i + 1u]) * X[xo + 1u] + bitcast<f32>(W[i + 2u]) * X[xo + 2u] + bitcast<f32>(W[i + 3u]) * X[xo + 3u];`,
      };
    case dtypes.bf16:
      return {
        n: 8,
        wordAligned: true,
        body: `let i = rw + 4u * k;
          let v0 = W[i]; let v1 = W[i + 1u]; let v2 = W[i + 2u]; let v3 = W[i + 3u];
          acc += bitcast<f32>(v0 << 16u) * X[xo] + bitcast<f32>(v0 & 0xffff0000u) * X[xo + 1u]
               + bitcast<f32>(v1 << 16u) * X[xo + 2u] + bitcast<f32>(v1 & 0xffff0000u) * X[xo + 3u]
               + bitcast<f32>(v2 << 16u) * X[xo + 4u] + bitcast<f32>(v2 & 0xffff0000u) * X[xo + 5u]
               + bitcast<f32>(v3 << 16u) * X[xo + 6u] + bitcast<f32>(v3 & 0xffff0000u) * X[xo + 7u];`,
      };
    case dtypes.f16:
      return {
        n: 8,
        wordAligned: true,
        body: `let i = rw + 4u * k;
          let h0 = unpack2x16float(W[i]); let h1 = unpack2x16float(W[i + 1u]);
          let h2 = unpack2x16float(W[i + 2u]); let h3 = unpack2x16float(W[i + 3u]);
          acc += h0.x * X[xo] + h0.y * X[xo + 1u] + h1.x * X[xo + 2u] + h1.y * X[xo + 3u]
               + h2.x * X[xo + 4u] + h2.y * X[xo + 5u] + h3.x * X[xo + 6u] + h3.y * X[xo + 7u];`,
      };
    case dtypes.mx8:
    case dtypes.f8be32:
      return fp8Wide(`e8m0(s8at(sb + c / 32u))`);
    case dtypes.f8be:
      return fp8Wide(`e8m0(s8at(sb + c / 128u))`);
    case dtypes.f8b:
      return fp8Wide(`bitcast<f32>(S[(sb >> 2u) + c / 128u])`);
    case dtypes.nv4:
      return {
        n: 16,
        wordAligned: true,
        body: `let i = rw + 2u * k;
          acc += (dot8fp4(W[i], xo) + dot8fp4(W[i + 1u], xo + 8u)) * e4m3(s8at(sb + k));`,
      };
    case dtypes.mx4:
      return {
        n: 32,
        wordAligned: true,
        body: `let i = rw + 4u * k;
          acc += (dot8fp4(W[i], xo) + dot8fp4(W[i + 1u], xo + 8u) + dot8fp4(W[i + 2u], xo + 16u) + dot8fp4(W[i + 3u], xo + 24u)) * e8m0(s8at(sb + k));`,
      };
    case dtypes.q8_0:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + k * 34u;
          var sum = 0.0;
          for (var i = 0u; i < 8u; i++) { sum += dot4i(w32at(b + 2u + 4u * i), xo + 4u * i); }
          acc += f16at(b) * sum;`,
      };
    // IQ formats: one 32-weight sub-block per step; grid rows come from S as two words.
    case dtypes.iq2_xxs:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 66u;
          let o = b + 2u + 8u * ((c % 256u) / 32u);
          let a0 = w32at(o); let a1 = w32at(o + 4u);
          var sum = 0.0;
          for (var l = 0u; l < 4u; l++) {
            let gi = (G2XXS >> 2u) + 2u * ((a0 >> (8u * l)) & 255u);
            let s = ksign((a1 >> (7u * l)) & 127u);
            sum += dot4s(S[gi], s, xo + 8u * l) + dot4s(S[gi + 1u], s >> 4u, xo + 8u * l + 4u);
          }
          acc += f16at(b) * (0.5 + f32(a1 >> 28u)) * 0.25 * sum;`,
      };
    case dtypes.iq1_s:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 50u;
          let ib = (c % 256u) / 32u;
          let qh = u16at(b + 34u + 2u * ib);
          let qs = w32at(b + 2u + 4u * ib);
          var sum = 0.0; var xs = 0.0;
          for (var l = 0u; l < 4u; l++) {
            let gi = (G1S >> 2u) + 2u * (((qs >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8u));
            let x8 = xo + 8u * l;
            sum += dot4i(S[gi], x8) + dot4i(S[gi + 1u], x8 + 4u);
            xs += X[x8] + X[x8 + 1u] + X[x8 + 2u] + X[x8 + 3u] + X[x8 + 4u] + X[x8 + 5u] + X[x8 + 6u] + X[x8 + 7u];
          }
          acc += f16at(b) * f32(2u * ((qh >> 12u) & 7u) + 1u) * (sum + select(0.125, -0.125, (qh & 0x8000u) != 0u) * xs);`,
      };
    case dtypes.iq3_xxs:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 98u;
          let ib = (c % 256u) / 32u;
          let a = w32at(b + 66u + 4u * ib);
          let q0 = w32at(b + 2u + 8u * ib); let q1 = w32at(b + 6u + 8u * ib);
          var sum = 0.0;
          for (var l = 0u; l < 4u; l++) {
            let qq = select(q0, q1, l >= 2u) >> (16u * (l % 2u));
            let s = ksign((a >> (7u * l)) & 127u);
            sum += dot4s(S[(G3XXS >> 2u) + (qq & 255u)], s, xo + 8u * l)
                 + dot4s(S[(G3XXS >> 2u) + ((qq >> 8u) & 255u)], s >> 4u, xo + 8u * l + 4u);
          }
          acc += f16at(b) * (0.5 + f32(a >> 28u)) * 0.5 * sum;`,
      };
    case dtypes.q4_0:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + k * 18u;
          var sum = 0.0;
          for (var i = 0u; i < 4u; i++) {
            let v = w32at(b + 2u + 4u * i);
            sum += dot4u(v & 0x0f0f0f0fu, xo + 4u * i) + dot4u((v >> 4u) & 0x0f0f0f0fu, xo + 16u + 4u * i)
                 - 8.0 * (sum4(xo + 4u * i) + sum4(xo + 16u + 4u * i));
          }
          acc += f16at(b) * sum;`,
      };
    case dtypes.iq4_nl:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + k * 18u;
          var sum = 0.0;
          for (var i = 0u; i < 4u; i++) {
            let v = w32at(b + 2u + 4u * i);
            sum += dot4nl(v, xo + 4u * i) + dot4nl(v >> 4u, xo + 16u + 4u * i);
          }
          acc += f16at(b) * sum;`,
      };
    // K and IQ super-blocks: one 32-weight sub-block per step, mirroring the per-element decoders.
    case dtypes.q2_k:
      return {
        n: 32,
        wordAligned: true,
        body: `let b = rb + (c / 256u) * 84u;
          let g = (c % 256u) / 32u;
          let qw = (b + 16u + 32u * (g / 4u)) >> 2u;
          let sh = 2u * (g % 4u);
          var q0 = 0.0; var q1 = 0.0; var x0 = 0.0; var x1 = 0.0;
          for (var i = 0u; i < 4u; i++) {
            q0 += dot4u((W[qw + i] >> sh) & 0x03030303u, xo + 4u * i); x0 += sum4(xo + 4u * i);
            q1 += dot4u((W[qw + 4u + i] >> sh) & 0x03030303u, xo + 16u + 4u * i); x1 += sum4(xo + 16u + 4u * i);
          }
          let s0 = u8at(b + 2u * g); let s1 = u8at(b + 2u * g + 1u);
          acc += f16at(b + 80u) * (f32(s0 & 15u) * q0 + f32(s1 & 15u) * q1)
               - f16at(b + 82u) * (f32(s0 >> 4u) * x0 + f32(s1 >> 4u) * x1);`,
      };
    case dtypes.q3_k:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 110u;
          let g = (c % 256u) / 32u;
          let n = g / 4u;
          let sh = 2u * (g % 4u);
          let hb = 4u * n + g % 4u;
          var a0 = 0.0; var a1 = 0.0;
          for (var i = 0u; i < 8u; i++) {
            let q = (w32at(b + 32u + 32u * n + 4u * i) >> sh) & 0x03030303u;
            let hm = (w32at(b + 4u * i) >> hb) & 0x01010101u;
            let t = dot4u(q | (hm << 2u), xo + 4u * i) - 4.0 * sum4(xo + 4u * i);
            if (i < 4u) { a0 += t; } else { a1 += t; }
          }
          acc += f16at(b + 108u) * (q3scale(b, 2u * g) * a0 + q3scale(b, 2u * g + 1u) * a1);`,
      };
    case dtypes.q4_k:
      return {
        n: 32,
        wordAligned: true,
        body: `let b = rb + (c / 256u) * 144u;
          let is = (c % 256u) / 32u;
          let qw = (b + 16u + 32u * (is / 2u)) >> 2u;
          let sh = 4u * (is % 2u);
          var sum = 0.0; var xs = 0.0;
          for (var i = 0u; i < 8u; i++) {
            sum += dot4u((W[qw + i] >> sh) & 0x0f0f0f0fu, xo + 4u * i);
            xs += sum4(xo + 4u * i);
          }
          let sm = kscale(b, is);
          acc += f16at(b) * sm.x * sum - f16at(b + 2u) * sm.y * xs;`,
      };
    case dtypes.q5_k:
      return {
        n: 32,
        wordAligned: true,
        body: `let b = rb + (c / 256u) * 176u;
          let is = (c % 256u) / 32u;
          let qw = (b + 48u + 32u * (is / 2u)) >> 2u;
          let hw = (b + 16u) >> 2u;
          let sh = 4u * (is % 2u);
          var sum = 0.0; var xs = 0.0;
          for (var i = 0u; i < 8u; i++) {
            let v = ((W[qw + i] >> sh) & 0x0f0f0f0fu) | (((W[hw + i] >> is) & 0x01010101u) << 4u);
            sum += dot4u(v, xo + 4u * i);
            xs += sum4(xo + 4u * i);
          }
          let sm = kscale(b, is);
          acc += f16at(b) * sm.x * sum - f16at(b + 2u) * sm.y * xs;`,
      };
    case dtypes.q6_k:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 210u;
          let g = (c % 256u) / 32u;
          let n = g / 4u; let qd = g % 4u;
          let qlb = b + 64u * n + 32u * (qd % 2u);
          let qhb = b + 128u + 32u * n;
          let nsh = 4u * (qd / 2u); let hsh = 2u * qd;
          var s0 = 0.0; var s1 = 0.0;
          for (var i = 0u; i < 8u; i++) {
            let v = ((w32at(qlb + 4u * i) >> nsh) & 0x0f0f0f0fu) | (((w32at(qhb + 4u * i) >> hsh) & 0x03030303u) << 4u);
            let t = dot4u(v, xo + 4u * i) - 32.0 * sum4(xo + 4u * i);
            if (i < 4u) { s0 += t; } else { s1 += t; }
          }
          acc += f16at(b + 208u) * (f32(i8at(b + 192u + 8u * n + 2u * qd)) * s0 + f32(i8at(b + 193u + 8u * n + 2u * qd)) * s1);`,
      };
    case dtypes.iq2_xs:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 74u;
          let ib = (c % 256u) / 32u;
          let qa = w32at(b + 2u + 8u * ib); let qb = w32at(b + 6u + 8u * ib);
          var s0 = 0.0; var s1 = 0.0;
          for (var l = 0u; l < 4u; l++) {
            let q = (select(qa, qb, l >= 2u) >> (16u * (l % 2u))) & 0xffffu;
            let gi = (G2XS >> 2u) + 2u * (q & 511u);
            let s = ksign(q >> 9u);
            let t = dot4s(S[gi], s, xo + 8u * l) + dot4s(S[gi + 1u], s >> 4u, xo + 8u * l + 4u);
            if (l < 2u) { s0 += t; } else { s1 += t; }
          }
          let sc = u8at(b + 66u + ib);
          acc += f16at(b) * 0.25 * ((0.5 + f32(sc & 15u)) * s0 + (0.5 + f32(sc >> 4u)) * s1);`,
      };
    case dtypes.iq2_s:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 82u;
          let ib = (c % 256u) / 32u;
          let qs = w32at(b + 2u + 4u * ib); let sg = w32at(b + 34u + 4u * ib);
          let qh = u8at(b + 66u + ib);
          var s0 = 0.0; var s1 = 0.0;
          for (var l = 0u; l < 4u; l++) {
            let gi = (G2S >> 2u) + 2u * (((qs >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u));
            let s = (sg >> (8u * l)) & 255u;
            let t = dot4s(S[gi], s, xo + 8u * l) + dot4s(S[gi + 1u], s >> 4u, xo + 8u * l + 4u);
            if (l < 2u) { s0 += t; } else { s1 += t; }
          }
          let sc = u8at(b + 74u + ib);
          acc += f16at(b) * 0.25 * ((0.5 + f32(sc & 15u)) * s0 + (0.5 + f32(sc >> 4u)) * s1);`,
      };
    case dtypes.iq3_s:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 110u;
          let ib = (c % 256u) / 32u;
          let q0 = w32at(b + 2u + 8u * ib); let q1 = w32at(b + 6u + 8u * ib);
          let qh = u8at(b + 66u + ib); let sg = w32at(b + 74u + 4u * ib);
          var sum = 0.0;
          for (var e = 0u; e < 8u; e++) {
            let idx = ((select(q0, q1, e >= 4u) >> (8u * (e % 4u))) & 255u) | (((qh >> e) & 1u) << 8u);
            sum += dot4s(S[(G3S >> 2u) + idx], sg >> (4u * e), xo + 4u * e);
          }
          acc += f16at(b) * f32(1u + 2u * ((u8at(b + 106u + ib / 2u) >> (4u * (ib % 2u))) & 15u)) * sum;`,
      };
    case dtypes.iq1_m:
      return {
        n: 32,
        wordAligned: false,
        body: `let b = rb + (c / 256u) * 56u;
          let ib = (c % 256u) / 32u;
          let dbits = (u16at(b + 48u) >> 12u) | ((u16at(b + 50u) >> 8u) & 0xf0u) | ((u16at(b + 52u) >> 4u) & 0xf00u) | (u16at(b + 54u) & 0xf000u);
          let qs = w32at(b + 4u * ib);
          let qh = u16at(b + 32u + 2u * ib);
          let scw = u16at(b + 48u + 2u * (ib / 2u));
          var tot = 0.0;
          for (var h = 0u; h < 2u; h++) {
            var part = 0.0;
            for (var e = 0u; e < 2u; e++) {
              let nib = (qh >> (8u * h + 4u * e)) & 15u;
              let gi = (G1S >> 2u) + 2u * (((qs >> (8u * (2u * h + e))) & 255u) | ((nib & 7u) << 8u));
              let x8 = xo + 16u * h + 8u * e;
              part += dot4i(S[gi], x8) + dot4i(S[gi + 1u], x8 + 4u)
                    + select(0.125, -0.125, (nib & 8u) != 0u) * (sum4(x8) + sum4(x8 + 4u));
            }
            tot += f32(2u * ((scw >> (3u * ((2u * ib + h) % 4u))) & 7u) + 1u) * part;
          }
          acc += unpack2x16float(dbits).x * tot;`,
      };
    case dtypes.iq4_xs:
      return {
        n: 32,
        wordAligned: true,
        body: `let b = rb + (c / 256u) * 136u;
          let ib = (c % 256u) / 32u;
          let qw = (b + 8u + 16u * ib) >> 2u;
          var sum = 0.0;
          for (var i = 0u; i < 4u; i++) {
            let v = W[qw + i];
            sum += dot4nl(v, xo + 4u * i) + dot4nl(v >> 4u, xo + 16u + 4u * i);
          }
          let lo = (u8at(b + 4u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
          let hi = (u16at(b + 2u) >> (2u * ib)) & 3u;
          acc += f16at(b) * (f32(lo | (hi << 4u)) - 32.0) * sum;`,
      };
  }
  return null;
}

/** Build the WGSL compute module for `dt` (exported for unit tests). */
export function buildShader(dt: number, subgroups: boolean): string {
  const dec = decoder(dt);
  const w = wide(dt);
  const prefix = subgroups ? "enable subgroups;\n" : "";
  const wideReduce = subgroups
    ? `
  let s = subgroupAdd(acc);
  let n_sg = 64u / sg_size;
  if (sg_inv == 0u) { sg_part[lid.y][lid.x / sg_size] = s; }
  workgroupBarrier();
  if (lid.x == 0u && in_bounds) {
    var total = 0.0;
    for (var g = 0u; g < n_sg; g++) { total += sg_part[lid.y][g]; }
    Y[p.y_off + r] = total * p.factor;
  }`
    : `
  part4[lid.y][lid.x] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid.x < s) { part4[lid.y][lid.x] += part4[lid.y][lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u && in_bounds) { Y[p.y_off + r] = part4[lid.y][0] * p.factor; }`;
  const wideArgs = subgroups
    ? `@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(subgroup_invocation_id) sg_inv: u32, @builtin(subgroup_size) sg_size: u32`
    : `@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u`;
  const wideShared = subgroups
    ? `var<workgroup> sg_part: array<array<f32, 16>, 4>;`
    : `var<workgroup> part4: array<array<f32, 64>, 4>;`;
  return `${prefix}${common}
${dec}
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn matvec(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let r = wid.x + wid.y * 65535u;
  if (r >= p.rows) { return; }
  let rb = p.data_base + r * p.row_bytes;
  var acc = 0.0;
  for (var c = t; c < p.cols; c += 256u) { acc += wv(r, rb, c) * X[p.x_off + c]; }
  part[t] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s) { part[t] += part[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { Y[p.y_off + r] = part[0] * p.factor; }
}
${
  w
    ? `${wideShared}
@compute @workgroup_size(64, 4)
fn matvecWide(${wideArgs}) {
  let base_row = (wid.x + wid.y * 65535u) * 4u;
  if (base_row >= p.rows) { return; }
  let r = base_row + lid.y;
  let in_bounds = r < p.rows;
  var acc = 0.0;
  if (in_bounds) {
    let rb = p.data_base + r * p.row_bytes;
    let rw = rb >> 2u;
    let sb = srow(r);
    _ = rw; _ = sb;
    let n_iter = p.cols / ${w.n}u;
    for (var k = lid.x; k < n_iter; k += 64u) {
      let c = k * ${w.n}u;
      let xo = p.x_off + c;
      _ = c;
      ${w.body}
    }
  }${wideReduce}
}`
    : ""
}
@compute @workgroup_size(256)
fn matvecT(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x + g.y * 65535u * 256u;
  if (c >= p.cols) { return; }
  var acc = 0.0;
  for (var r = 0u; r < p.rows; r++) {
    acc += wv(r, p.data_base + r * p.row_bytes, c) * X[p.x_off + r];
  }
  Y[p.y_off + c] += acc * p.factor;
}
`;
}

/**
 * Gated activations between FFN projections, in place in the batch's temp buffer (engine
 * gpu.Chain): kind in `cols`, parameters in `factor` and `row_bytes` (f32 bits), as common.Act.
 */
export const actShader = /* wgsl */ `
struct P { rows: u32, cols: u32, row_bytes: u32, data_base: u32, scale_row_bytes: u32, scale_base: u32, scale_row_div: u32, row0: u32, factor: f32, transposed: u32, x_off: u32, y_off: u32 };
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
fn sigm(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn act(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i >= p.rows) { return; }
  let g = Y[p.x_off + i];
  let u = Y[p.y_off + i];
  let a = p.factor;
  let b = bitcast<f32>(p.row_bytes);
  var r = 0.0;
  switch p.cols {
    case 0u: { r = g * sigm(g) * u; }
    case 1u: { let c = min(g, a); r = c * sigm(c) * clamp(u, -a, a); }
    case 2u: { r = a * tanh(g / a) * sigm(g) * b * tanh(u / b); }
    case 3u: { r = 0.5 * g * (1.0 + tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u; }
    default: { let c = min(g, b); r = c * sigm(a * c) * (clamp(u, -b, b) + 1.0); }
  }
  Y[p.x_off + i] = r;
}
`;

const align = (x: number) => Math.ceil(x / 64) * 64;
const align4 = (x: number) => Math.ceil(x / 4) * 4;
/**
 * Spare bytes after every weight buffer's data. Kernels read whole words; D3D12 may merge two
 * adjacent word loads into one, which reads as zero when its second word is past the end.
 */
const tailPad = 4;
const STREAM_CHUNK = 16 << 20;

const layoutEntry = (type: GPUBufferBindingType, binding: number): GPUBindGroupLayoutEntry => ({
  binding,
  visibility: GPUShaderStage.COMPUTE,
  buffer: { type },
});

/** engine gpu.Job: 13 u32/f32 words, padding, then two u64 addresses. */
const jobSize = 72;

interface Job {
  buf: number;
  dtype: number;
  rows: number;
  cols: number;
  dataOff: number;
  rowBytes: number;
  scaleOff: number;
  scaleRowBytes: number;
  scaleRowDiv: number;
  transposed: boolean;
  /** `x` / `y` are float offsets into the batch's temp buffer (engine gpu.x_temp / y_temp). */
  xTemp: boolean;
  yTemp: boolean;
  /** An activation, not a matrix-vector product (engine gpu.act_flag). */
  act: boolean;
  factor: number;
  row0: number;
  /** The IQ lattice buffer, for `gridDtypes`. */
  aux: number;
  x: number;
  y: number;
}

export interface ChunkPlan {
  rowStart: number;
  /** 0 marks an unchunked raw buffer (fits in one GPUBuffer). */
  rowCount: number;
  wOff: number;
  wLen: number;
  sOff: number;
  sLen: number;
  scaleBase: number;
  bufSize: number;
}

/**
 * Plan one or more GPUBuffer chunks for a matrix so matrices larger than `maxBufferSize`
 * (e.g. a 2-4 GiB lm_head on a 1-2 GiB limit GPU) load seamlessly in VRAM.
 */
export function planChunks(
  rows: number,
  rowBytes: number,
  nbytes: number,
  scaleNbytes: number,
  scaleRowBytes: number,
  scaleRowDiv: number,
  maxBufferSize: number,
): ChunkPlan[] | null {
  const split = scaleNbytes > 0;
  const singleScaleBase = split ? align(nbytes) : 0;
  const singleSize = align4(split ? singleScaleBase + scaleNbytes : nbytes) + tailPad;
  if (singleSize <= maxBufferSize) {
    return [
      {
        rowStart: 0,
        rowCount: 0,
        wOff: 0,
        wLen: nbytes,
        sOff: 0,
        sLen: scaleNbytes,
        scaleBase: singleScaleBase,
        bufSize: Math.max(4, singleSize),
      },
    ];
  }
  if (rows <= 0 || rowBytes <= 0) return null;
  const perRow = rowBytes + (split ? scaleRowBytes / scaleRowDiv : 0);
  const rowsPer =
    Math.floor(Math.floor((maxBufferSize - 128) / perRow) / scaleRowDiv) * scaleRowDiv;
  if (rowsPer <= 0) return null;
  const out: ChunkPlan[] = [];
  for (let r0 = 0; r0 < rows; r0 += rowsPer) {
    const rc = Math.min(rowsPer, rows - r0);
    const wOff = r0 * rowBytes;
    const wLen = Math.min(rc * rowBytes, nbytes - wOff);
    const sOff = split ? Math.floor(r0 / scaleRowDiv) * scaleRowBytes : 0;
    const sRows = split ? Math.ceil(rc / scaleRowDiv) : 0;
    const sLen = split ? Math.min(sRows * scaleRowBytes, scaleNbytes - sOff) : 0;
    const scaleBase = sLen > 0 ? align(wLen) : 0;
    const bufSize = align4(sLen > 0 ? scaleBase + sLen : wLen) + tailPad;
    if (bufSize > maxBufferSize) return null;
    out.push({ rowStart: r0, rowCount: rc, wOff, wLen, sOff, sLen, scaleBase, bufSize });
  }
  return out;
}

type Kind = "matvec" | "matvecT" | "matvecWide" | "act";

interface GpuChunk {
  buf: GPUBuffer;
  rowStart: number;
  rowCount: number;
  scaleBase: number;
}

interface GpuEntry {
  totalBytes: number;
  chunks: GpuChunk[];
  binds: Map<string, GPUBindGroup>;
}

/** Write `bytes` to `buf` at 4-byte aligned `dstOff`, padding a short tail to 4 bytes. */
function writeAligned(dev: GPUDevice, buf: GPUBuffer, dstOff: number, bytes: Uint8Array): void {
  const whole = bytes.byteLength - (bytes.byteLength % 4);
  if (whole) dev.queue.writeBuffer(buf, dstOff, bytes.buffer, bytes.byteOffset, whole);
  if (whole < bytes.byteLength) {
    const tail = new Uint8Array(4);
    tail.set(bytes.subarray(whole));
    dev.queue.writeBuffer(buf, dstOff + whole, tail);
  }
}

export class GpuExecutor {
  readonly info: GpuInfo;
  readonly #dev: GPUDevice;
  readonly #mem: WebAssembly.Memory;
  readonly #bufs = new Map<number, GpuEntry>();
  readonly #pipes = new Map<string, GPUComputePipeline>();
  readonly #subgroups: boolean;
  /** One layout for every kernel: binding 4 uses dynamic offsets so bind groups cache forever. */
  readonly #layout: GPUBindGroupLayout;
  readonly #pipeLayout: GPUPipelineLayout;
  /** Input, output, readback and parameter buffers, kept across batches and grown on demand. */
  readonly #staging = new Map<string, GPUBuffer>();
  #budget: number;
  #used = 0;
  #nextId = 1;
  /** Dispatch kinds (with their temp inputs and outputs) that passed validation once. */
  readonly #validated = new Set<string>();
  #uncapturedError: string | null = null;
  /** The batch from gpuSubmit, until gpuWait collects it. */
  #pending: Promise<number> | null = null;

  private constructor(
    dev: GPUDevice,
    mem: WebAssembly.Memory,
    budget: number,
    info: GpuInfo,
    subgroups: boolean,
  ) {
    this.#dev = dev;
    this.#mem = mem;
    this.#budget = budget;
    this.info = info;
    this.#subgroups = subgroups;
    dev.addEventListener("uncapturederror", (e) => {
      this.#uncapturedError = (e as GPUUncapturedErrorEvent).error.message;
    });
    this.#layout = dev.createBindGroupLayout({
      entries: [
        layoutEntry("read-only-storage", 0),
        layoutEntry("read-only-storage", 1),
        layoutEntry("read-only-storage", 2),
        layoutEntry("storage", 3),
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 48 },
        },
      ],
    });
    this.#pipeLayout = dev.createPipelineLayout({ bindGroupLayouts: [this.#layout] });
  }

  static async create(memory: WebAssembly.Memory, budget: number): Promise<GpuExecutor | null> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const requiredFeatures: GPUFeatureName[] = [];
    const sgMin = adapter.info.subgroupMinSize ?? 0;
    const sgMax = adapter.info.subgroupMaxSize ?? 0;
    const wantSubgroups =
      adapter.features.has("subgroups") && sgMin >= 4 && sgMax > 0 && sgMax <= 64;
    if (wantSubgroups) requiredFeatures.push("subgroups");
    if (adapter.features.has("shader-f16")) requiredFeatures.push("shader-f16");
    // Ask for everything the adapter allows: bigger buffers keep whole matrices (embeddings,
    // fused experts) on the GPU, bigger bindings mean fewer windows per matrix.
    const dev = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
        maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      },
    });
    return new GpuExecutor(
      dev,
      memory,
      budget,
      {
        vendor: adapter.info.vendor,
        architecture: adapter.info.architecture,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
      dev.features.has("subgroups") && wantSubgroups,
    );
  }

  async handle(code: Op, a: number, b: number): Promise<number> {
    // A submitted batch holds the staging buffers: anything else waits for it first.
    const pending = this.#pending;
    this.#pending = null;
    if (code === op.gpuWait) return pending ?? 0;
    if (pending) await pending.catch(() => -1);
    switch (code) {
      case op.gpuSubmit: {
        // #run copies the jobs and inputs before its first await, so the engine may go on.
        const p = this.#run(a, b);
        p.catch(() => {}); // reported to the engine by gpuWait
        this.#pending = p;
        return 0;
      }
      case op.gpuAlloc:
        return this.#upload(a, b);
      case op.gpuFree: {
        const entry = this.#bufs.get(a);
        if (entry) {
          this.#used -= entry.totalBytes;
          for (const c of entry.chunks) c.buf.destroy();
          this.#bufs.delete(a);
        }
        return 0;
      }
      case op.gpuRun:
        return this.#run(a, b);
      default:
        return -1;
    }
  }

  /** Allocate a GPUBuffer, returning null and tightening `#budget` on device OOM. */
  async #allocBuf(size: number): Promise<GPUBuffer | null> {
    this.#dev.pushErrorScope("out-of-memory");
    const buf = this.#dev.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (await this.#dev.popErrorScope()) {
      buf.destroy();
      this.#budget = Math.min(this.#budget, this.#used + size - 1);
      return null;
    }
    return buf;
  }

  /** A new buffer holding `len` bytes at `src`, or 0 when over budget or the device is full. */
  async #upload(src: number, len: number): Promise<number> {
    const size = align4(len) + tailPad;
    if (this.#used + size > this.#budget || size > this.#dev.limits.maxBufferSize) return 0;
    const buf = await this.#allocBuf(size);
    if (!buf) return 0;
    if (src + len > this.#mem.buffer.byteLength) refreshBuffer(this.#mem);
    writeAligned(this.#dev, buf, 0, new Uint8Array(this.#mem.buffer, src, len));
    const id = this.#nextId++;
    this.#bufs.set(id, {
      totalBytes: size,
      chunks: [{ buf, rowStart: 0, rowCount: 0, scaleBase: 0 }],
      binds: new Map(),
    });
    this.#used += size;
    return id;
  }

  /**
   * Stream a dense matrix (and optional scales) straight from `reader` into VRAM in 16 MiB
   * chunks, using zero engine RAM and sharding matrices past `maxBufferSize` across row chunks.
   */
  async loadFromReader(
    reader: Reader,
    descPtr: number,
    onRead: (bytes: number, file: number) => void,
  ): Promise<number> {
    if (descPtr + 56 > this.#mem.buffer.byteLength) refreshBuffer(this.#mem);
    const dv = new DataView(this.#mem.buffer, descPtr, 56);
    const file = dv.getUint32(0, true);
    const scaleFile = dv.getUint32(4, true);
    const offset = Number(dv.getBigUint64(8, true));
    const nbytes = Number(dv.getBigUint64(16, true));
    const scaleOffset = Number(dv.getBigUint64(24, true));
    const scaleNbytes = Number(dv.getBigUint64(32, true));
    const rowBytes = dv.getUint32(40, true);
    const rows = dv.getUint32(44, true);
    const scaleRowBytes = dv.getUint32(48, true);
    const scaleRowDiv = Math.max(1, dv.getUint32(52, true));
    const plans = planChunks(
      rows,
      rowBytes,
      nbytes,
      scaleNbytes,
      scaleRowBytes,
      scaleRowDiv,
      this.#dev.limits.maxBufferSize,
    );
    if (!plans) return 0;
    const totalBytes = plans.reduce((s, p) => s + p.bufSize, 0);
    if (this.#used + totalBytes > this.#budget) return 0;
    const chunks: GpuChunk[] = [];
    for (const pl of plans) {
      // oxlint-disable-next-line no-await-in-loop -- allocate sequentially to stop immediately on OOM
      const buf = await this.#allocBuf(pl.bufSize);
      if (!buf) {
        for (const c of chunks) c.buf.destroy();
        this.#budget = Math.min(this.#budget, this.#used + totalBytes - 1);
        return 0;
      }
      chunks.push({ buf, rowStart: pl.rowStart, rowCount: pl.rowCount, scaleBase: pl.scaleBase });
    }
    try {
      const streamInto = async (
        buf: GPUBuffer,
        f: number,
        fileOff: number,
        len: number,
        dstBase: number,
      ) => {
        for (let done = 0; done < len; done += STREAM_CHUNK) {
          const take = Math.min(STREAM_CHUNK, len - done);
          // oxlint-disable-next-line no-await-in-loop -- bounded streaming window keeps peak JS RAM at 16 MiB
          await reader.read([{ file: f, offset: fileOff + done, len: take }], (_, b) => {
            writeAligned(this.#dev, buf, dstBase + done, b);
            onRead(b.byteLength, f);
          });
        }
      };
      for (let i = 0; i < plans.length; i++) {
        const pl = plans[i]!;
        const ch = chunks[i]!;
        // oxlint-disable-next-line no-await-in-loop -- sequential stream per chunk bounds JS heap
        await streamInto(ch.buf, file, offset + pl.wOff, pl.wLen, 0);
        if (pl.sLen > 0) {
          // oxlint-disable-next-line no-await-in-loop -- sequential stream per chunk bounds JS heap
          await streamInto(ch.buf, scaleFile, scaleOffset + pl.sOff, pl.sLen, pl.scaleBase);
        }
      }
    } catch (err) {
      for (const c of chunks) c.buf.destroy();
      throw err;
    }
    const id = this.#nextId++;
    this.#bufs.set(id, { totalBytes, chunks, binds: new Map() });
    this.#used += totalBytes;
    return id;
  }

  /** The staging buffer `name`, at least `size` bytes (grown by doubling). */
  #stage(name: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const old = this.#staging.get(name);
    if (old && old.size >= size) return old;
    old?.destroy();
    const buf = this.#dev.createBuffer({ size: Math.max(size, 2 * (old?.size ?? 0), 4096), usage });
    this.#staging.set(name, buf);
    if (name !== "back") for (const e of this.#bufs.values()) e.binds.clear();
    return buf;
  }

  async #pipe(dtype: number, entry: Kind): Promise<GPUComputePipeline> {
    const key = entry === "act" ? entry : `${dtype}:${entry}`;
    let p = this.#pipes.get(key);
    if (!p) {
      const module = this.#dev.createShaderModule({
        label: key,
        code: entry === "act" ? actShader : buildShader(dtype, this.#subgroups),
      });
      const info = await module.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === "error");
      if (errs.length) {
        const detail = errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ");
        throw new Error(`WGSL compile failed (${key}): ${detail}`);
      }
      p = await this.#dev.createComputePipelineAsync({
        layout: this.#pipeLayout,
        compute: { module, entryPoint: entry },
      });
      this.#pipes.set(key, p);
    }
    return p;
  }

  async #run(at: number, n: number): Promise<number> {
    if (this.#uncapturedError) {
      const msg = this.#uncapturedError;
      this.#uncapturedError = null;
      throw new Error(`GPU matrix-vector batch failed: ${msg}`);
    }
    // Refresh the SharedArrayBuffer view in case the engine grew linear memory since last call.
    refreshBuffer(this.#mem);
    const v = new DataView(this.#mem.buffer, at, n * jobSize);
    const jobs: Job[] = Array.from({ length: n }, (_, i) => {
      const o = i * jobSize;
      const u = (k: number) => v.getUint32(o + 4 * k, true);
      const flags = u(9);
      return {
        buf: u(0),
        dtype: u(1),
        rows: u(2),
        cols: u(3),
        dataOff: u(4),
        rowBytes: u(5),
        scaleOff: u(6),
        scaleRowBytes: u(7),
        scaleRowDiv: Math.max(1, u(8)),
        transposed: (flags & 1) !== 0,
        xTemp: (flags & 2) !== 0,
        yTemp: (flags & 4) !== 0,
        act: (flags & 8) !== 0,
        factor: v.getFloat32(o + 40, true),
        row0: u(11),
        aux: u(12),
        x: Number(v.getBigUint64(o + 56, true)),
        y: Number(v.getBigUint64(o + 64, true)),
      };
    });
    const bad = (j: Job) =>
      j.act
        ? j.dtype > 4
        : !supported.has(j.dtype) ||
          !this.#bufs.has(j.buf) ||
          (gridDtypes.has(j.dtype) && !this.#bufs.has(j.aux)) ||
          (j.xTemp && j.yTemp) || // one buffer cannot be bound read-only and writable at once
          (j.transposed && j.yTemp); // matvecT accumulates, and only Y is cleared
    if (jobs.some(bad)) return -1;
    const dev = this.#dev;
    // Deduplicate identical input vectors (e.g. 16 routed experts sharing x) and pack one upload.
    // Temp inputs and outputs stay on the GPU: no upload, no readback.
    const ins = jobs.map((j) => (j.transposed ? j.rows : j.cols));
    const outs = jobs.map((j) => (j.transposed ? j.cols : j.rows));
    const xSeen = new Map<string, number>();
    const xOff: number[] = [];
    const xCopies: { off: number; ptr: number; len: number }[] = [];
    const yOff: number[] = [];
    let xs = 0;
    let ys = 0;
    let ts = 1;
    jobs.forEach((j, i) => {
      if (j.act) {
        xOff.push(j.x);
        yOff.push(j.y);
        ts = Math.max(ts, j.x + j.rows, j.y + j.rows);
        return;
      }
      const len = ins[i]!;
      if (j.xTemp) {
        xOff.push(j.x);
        ts = Math.max(ts, j.x + len);
      } else {
        const xk = `${j.x}:${len}`;
        let off = xSeen.get(xk);
        if (off === undefined) {
          off = xs;
          xSeen.set(xk, off);
          xCopies.push({ off, ptr: j.x, len });
          xs += align(len);
        }
        xOff.push(off);
      }
      if (j.yTemp) {
        yOff.push(j.y);
        ts = Math.max(ts, j.y + outs[i]!);
      } else {
        yOff.push(ys);
        ys += align(outs[i]!);
      }
    });
    const xBuf = this.#stage("x", xs * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const yBuf = this.#stage(
      "y",
      ys * 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    );
    const tBuf = this.#stage("t", ts * 4, GPUBufferUsage.STORAGE);
    const back = this.#stage("back", ys * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    if (xCopies.length === 1) {
      const c = xCopies[0]!;
      dev.queue.writeBuffer(xBuf, 0, this.#mem.buffer, c.ptr, c.len * 4);
    } else if (xCopies.length > 1) {
      const xPack = new Float32Array(xs);
      for (const c of xCopies) xPack.set(new Float32Array(this.#mem.buffer, c.ptr, c.len), c.off);
      dev.queue.writeBuffer(xBuf, 0, xPack);
    }
    const entryKind = (j: Job): Kind => {
      if (j.act) return "act";
      if (j.transposed) return "matvecT" as const;
      const w = wide(j.dtype);
      if (!w || j.cols % w.n !== 0) return "matvec" as const;
      if (w.wordAligned && (j.dataOff % 4 !== 0 || j.rowBytes % 4 !== 0)) return "matvec" as const;
      return "matvecWide" as const;
    };
    const kinds = jobs.map(entryKind);
    const pipes = await Promise.all(jobs.map((j, i) => this.#pipe(j.dtype, kinds[i]!)));
    // Split each job across buffer chunks (for > maxBufferSize matrices) and binding windows.
    const maxBind = dev.limits.maxStorageBufferBindingSize;
    interface Win {
      i: number;
      /** Absent for an activation. */
      chunk?: GpuChunk;
      chunkIdx: number;
      /** Row offset within the chunk's buffer. */
      localR0: number;
      /** Logical row offset relative to the job's j.row0. */
      jobRelR0: number;
      rows: number;
    }
    const windows: Win[] = [];
    jobs.forEach((j, i) => {
      if (j.act) {
        windows.push({ i, chunkIdx: -1, localR0: 0, jobRelR0: 0, rows: j.rows });
        return;
      }
      const entry = this.#bufs.get(j.buf)!;
      const rowsPer = Math.max(1, Math.floor((maxBind - 512) / j.rowBytes));
      const chunked = entry.chunks[0]!.rowCount > 0;
      if (!chunked) {
        const ch = entry.chunks[0]!;
        for (let rel = 0; rel < j.rows; rel += rowsPer) {
          windows.push({
            i,
            chunk: ch,
            chunkIdx: 0,
            localR0: j.row0 + rel,
            jobRelR0: rel,
            rows: Math.min(rowsPer, j.rows - rel),
          });
        }
      } else {
        const jEnd = j.row0 + j.rows;
        entry.chunks.forEach((ch, ci) => {
          const cStart = ch.rowStart;
          const cEnd = ch.rowStart + ch.rowCount;
          const lo = Math.max(j.row0, cStart);
          const hi = Math.min(jEnd, cEnd);
          if (lo >= hi) return;
          for (let r = lo; r < hi; r += rowsPer) {
            windows.push({
              i,
              chunk: ch,
              chunkIdx: ci,
              localR0: r - cStart,
              jobRelR0: r - j.row0,
              rows: Math.min(rowsPer, hi - r),
            });
          }
        });
      }
    });
    const slot = Math.max(256, dev.limits.minUniformBufferOffsetAlignment);
    const params = new ArrayBuffer(windows.length * slot);
    const ub = this.#stage(
      "params",
      params.byteLength,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );
    // Check each new kind of dispatch once; afterwards only uncaptured errors are reported.
    const shapes = jobs.map((j, i) => `${kinds[i]}${j.xTemp ? "x" : ""}${j.yTemp ? "y" : ""}`);
    const validate = shapes.some((s) => !this.#validated.has(s));
    if (validate) dev.pushErrorScope("validation");
    const enc = dev.createCommandEncoder();
    // Only matvecT accumulates into Y; non-transposed kernels overwrite every output element.
    if (jobs.some((j) => j.transposed)) enc.clearBuffer(yBuf, 0, ys * 4);
    const pass = enc.beginComputePass();
    let lastPipe: GPUComputePipeline | null = null;
    let actBind: GPUBindGroup | undefined;
    const use = (pipe: GPUComputePipeline) => {
      if (pipe !== lastPipe) {
        pass.setPipeline(pipe);
        lastPipe = pipe;
      }
    };
    windows.forEach(({ i, chunk, chunkIdx, localR0, jobRelR0, rows }, k) => {
      const j = jobs[i]!;
      if (!chunk) {
        // Activation: rows, kind, parameter b (f32 bits), parameter a, gate and up offsets.
        const pu = new Uint32Array(params, k * slot, 12);
        pu.set([j.rows, j.dtype, j.cols]);
        new Float32Array(params, k * slot + 32, 1)[0] = j.factor;
        pu[10] = j.x;
        pu[11] = j.y;
        actBind ??= dev.createBindGroup({
          layout: this.#layout,
          entries: [
            { binding: 0, resource: { buffer: xBuf } },
            { binding: 1, resource: { buffer: xBuf } },
            { binding: 2, resource: { buffer: xBuf } },
            { binding: 3, resource: { buffer: tBuf } },
            { binding: 4, resource: { buffer: ub, offset: 0, size: 48 } },
          ],
        });
        use(pipes[i]!);
        pass.setBindGroup(0, actBind, [k * slot]);
        const groups = Math.ceil(j.rows / 256);
        pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
        return;
      }
      const entry = this.#bufs.get(j.buf)!;
      const w = chunk.buf;
      const chunked = chunk.rowCount > 0;
      const dataBase = chunked ? 0 : j.dataOff;
      const scaleBase = chunked ? chunk.scaleBase : j.scaleOff;
      const start = dataBase + localR0 * j.rowBytes;
      const wOff = Math.floor(start / 256) * 256;
      const wSize = Math.min(w.size - wOff, align4(start - wOff + rows * j.rowBytes) + 4);
      const split = j.scaleRowBytes > 0;
      const sStart = split ? scaleBase + Math.floor(localR0 / j.scaleRowDiv) * j.scaleRowBytes : 0;
      const sOff = Math.floor(sStart / 256) * 256;
      const sSize = split
        ? Math.min(
            w.size - sOff,
            align4(sStart - sOff + (Math.ceil(rows / j.scaleRowDiv) + 1) * j.scaleRowBytes) + 4,
          )
        : 4;
      const pu = new Uint32Array(params, k * slot, 12);
      pu.set([
        rows,
        j.cols,
        j.rowBytes,
        start - wOff,
        j.scaleRowBytes,
        split ? sStart - sOff : 0,
        j.scaleRowDiv,
        localR0 % j.scaleRowDiv,
      ]);
      new Float32Array(params, k * slot + 32, 1)[0] = j.factor;
      pu[9] = j.transposed ? 1 : 0;
      pu[10] = xOff[i]! + (j.transposed ? jobRelR0 : 0);
      pu[11] = yOff[i]! + (j.transposed ? 0 : jobRelR0);
      const xb = j.xTemp ? tBuf : xBuf;
      const yb = j.yTemp ? tBuf : yBuf;
      const grid = gridDtypes.has(j.dtype) ? this.#bufs.get(j.aux)!.chunks[0]!.buf : null;
      const bindKey = `${chunkIdx}:${wOff}:${wSize}:${split ? sOff : 0}:${sSize}:${+j.xTemp}${+j.yTemp}:${grid ? j.aux : 0}`;
      let bind = entry.binds.get(bindKey);
      if (!bind) {
        bind = dev.createBindGroup({
          layout: this.#layout,
          entries: [
            { binding: 0, resource: { buffer: w, offset: wOff, size: wSize } },
            {
              binding: 1,
              resource: grid
                ? { buffer: grid }
                : {
                    buffer: w,
                    offset: split ? sOff : 0,
                    size: Math.min(sSize, w.size - (split ? sOff : 0)),
                  },
            },
            { binding: 2, resource: { buffer: xb, size: xb.size } },
            { binding: 3, resource: { buffer: yb, size: yb.size } },
            { binding: 4, resource: { buffer: ub, offset: 0, size: 48 } },
          ],
        });
        entry.binds.set(bindKey, bind);
      }
      use(pipes[i]!);
      pass.setBindGroup(0, bind, [k * slot]);
      const kind = kinds[i]!;
      const groups =
        kind === "matvecT"
          ? Math.ceil(j.cols / 256)
          : kind === "matvecWide"
            ? Math.ceil(rows / 4)
            : rows;
      pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    });
    pass.end();
    dev.queue.writeBuffer(ub, 0, params);
    if (ys > 0) enc.copyBufferToBuffer(yBuf, 0, back, 0, ys * 4);
    dev.queue.submit([enc.finish()]);
    if (validate) {
      const error = await dev.popErrorScope();
      if (error) throw new Error(`GPU matrix-vector batch failed: ${error.message}`);
      for (const s of shapes) this.#validated.add(s);
    }
    if (ys === 0) {
      await dev.queue.onSubmittedWorkDone();
      return 0;
    }
    await back.mapAsync(GPUMapMode.READ, 0, ys * 4);
    const out = new Float32Array(back.getMappedRange(0, ys * 4));
    jobs.forEach((j, i) => {
      if (j.act || j.yTemp) return;
      new Float32Array(this.#mem.buffer, j.y, outs[i]!).set(
        out.subarray(yOff[i]!, yOff[i]! + outs[i]!),
      );
    });
    back.unmap();
    return 0;
  }
}
