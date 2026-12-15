// WebGPU engine: the gated Fourier neural operator and the FDTD reference solver.
// Channels are packed in groups of four (vec4), so width and hidden size are multiples of 4.
// The network keeps at most 2 * M * M Fourier modes per channel, so the truncated transforms
// are done as direct sums with a twiddle table; no FFT library is needed.

const N = 128, STEPS = 16, L = Math.SQRT1_2;
const RING = 8, SUB = STEPS / RING;      // staggered states, solver steps per shown frame

const HEAD = `
const N = ${N}u; const NI = ${N}; const L = ${L};
struct P { a: vec4f, b: vec4f };
`;

const FDTD = HEAD + `
@group(0) @binding(0) var<storage, read> src: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2f>;
@group(0) @binding(2) var<storage, read> k: array<vec4f>;   // c0, c1, c2, air
@group(0) @binding(3) var<uniform> u: P;                    // a: source x, y, sigma, amplitude
fn p(x: i32, y: i32) -> f32 {
  if (x < 0 || y < 0 || x >= NI || y >= NI) { return 0.; }
  return src[y * NI + x].x;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = i32(g.x); let y = i32(g.y); let i = g.y * N + g.x;
  let s = src[i]; let c = k[i];
  var v = c.x * s.x + c.y * (p(x-1,y) + p(x+1,y) + p(x,y-1) + p(x,y+1)) - c.z * (s.x - L * s.y);
  let d = vec2f(f32(x), f32(y)) - u.a.xy;
  let r = dot(d, d) / (2. * u.a.z * u.a.z);
  v += c.w * u.a.w * (1. - r) * exp(-r);                      // zero-mean (Ricker) source
  dst[i] = vec2f(v, (v - s.x) / L);
}`;

// dst = (a.x * dst + a.y * one + a.z * two) * air + pulse of amplitude b.w at b.xy, width b.z
const MIX = HEAD + `
@group(0) @binding(0) var<storage, read> one: array<vec2f>;
@group(0) @binding(1) var<storage, read> two: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2f>;
@group(0) @binding(3) var<storage, read> k: array<vec4f>;
@group(0) @binding(4) var<uniform> u: P;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; let d = vec2f(f32(i % N), f32(i / N)) - u.b.xy;
  var v = u.a.y * one[i] + u.a.z * two[i];
  if (u.a.x != 0.) { v += u.a.x * dst[i]; }
  if (u.b.w != 0.) { let r = dot(d, d) / (2. * u.b.z * u.b.z); v.x += u.b.w * (1. - r) * exp(-r); }
  dst[i] = v * k[i].w;
}`;

const conv = (inG, outG, size, dil, act) => HEAD + `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> w: array<mat4x4f>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
fn erf(v: vec4f) -> vec4f {
  let a = abs(v);
  let d = 1. + a*(.0705230784 + a*(.0422820123 + a*(.0092705272 + a*(.0001520143 + a*(.0002765672 + a*.0000430638)))));
  let d2 = d*d; let d4 = d2*d2; let d8 = d4*d4;
  return sign(v) * (1. - 1. / (d8*d8));
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let o = g.z; var s = bias[o];
  for (var j = 0; j < ${size}; j++) { for (var i = 0; i < ${size}; i++) {
    let xx = i32(g.x) + (i - ${size >> 1}) * ${dil}; let yy = i32(g.y) + (j - ${size >> 1}) * ${dil};
    if (xx < 0 || yy < 0 || xx >= NI || yy >= NI) { continue; }
    let at = u32(yy) * N + u32(xx); let wi = (o * ${size * size}u + u32(j * ${size} + i)) * ${inG}u;
    for (var c = 0u; c < ${inG}u; c++) { s += w[wi + c] * x[c * N * N + at]; }
  } }
  ${act ? "s = .5 * s * (1. + erf(s * 0.70710678));" : ""}
  y[o * N * N + g.y * N + g.x] = s;
}`;

const lift = (G) => HEAD + `
@group(0) @binding(0) var<storage, read> s: array<vec2f>;
@group(0) @binding(1) var<storage, read> w: array<mat2x4f>;
@group(0) @binding(2) var<storage, read> gate: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) g: vec3u) {
  let at = g.y * N + g.x; let o = g.z * N * N + at;
  y[o] = (w[g.z] * s[at]) * (1. + gate[o]);
}`;

const head = (G) => HEAD + `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> w: array<mat4x2f>;
@group(0) @binding(2) var<storage, read> k: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> y: array<vec2f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let at = g.y * N + g.x; var s = vec2f(0.);
  for (var c = 0u; c < ${G}u; c++) { s += w[c] * x[c * N * N + at]; }
  y[at] = s * k[at].w;
}`;

// Exact conservation of the net volume flow Q = sum(w_p p + w_q q) and the energy limit, see roomfno/model.py.
// FLOW writes Q, energy, sum of q and air cells per row (a.x: offset 0 before, 1 after the step).
// FIX needs the energy after the flow correction g: a uniform shift c g of q adds c g sum(q) + (c g)^2 n / 2.
const FLOW = HEAD + `
@group(0) @binding(0) var<storage, read> s: array<vec2f>;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;   // w.w is 1 in air
@group(0) @binding(2) var<storage, read_write> rows: array<vec4f>;
@group(0) @binding(3) var<uniform> u: P;
fn old(i: u32) -> f32 { return s[i].x - L * s[i].y; }
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) g: vec3u) {
  var t = vec4f(0.);
  for (var x = 0u; x < N; x++) { let i = g.x * N + x;
    if (w[i].w < .5) { continue; }                            // the border is always solid
    var lap = 0.; for (var d = 0; d < 4; d++) { let j = u32(i32(i) + array(1, -1, NI, -NI)[d]); lap += w[j].w * (old(j) - old(i)); }
    t += vec4f(dot(s[i], w[i].xy), .5 * s[i].y * s[i].y - .5 * s[i].x * lap, s[i].y, 1.);
  }
  rows[u32(u.a.x) * N + g.x] = t;
}`;
const FIX = HEAD + `
@group(0) @binding(0) var<storage, read> rows: array<vec4f>;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> s: array<vec2f>;
var<workgroup> scale: f32;
var<workgroup> gap: f32;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  if (l == 0u) {
    var a = vec4f(0.); var b = vec4f(0.); var c = 0.; for (var i = 0u; i < N; i++) { a += rows[i]; b += rows[N + i]; }
    for (var i = 0u; i < N * N; i += 1u) { if (w[i].w > .5) { c = w[i].z; break; } }
    let h = c * (a.x - b.x); let after = b.y + h * b.z + .5 * h * h * b.w;
    scale = sqrt(min(1., max(a.y, 0.) / max(after, 1e-30))); gap = a.x - scale * b.x;
  }
  workgroupBarrier();
  s[g.x] = scale * s[g.x] + vec2f(0., gap * w[g.x].z);
}`;

const SP = (M) => HEAD + `
const M = ${M}u; const M2 = ${2 * M}u;
fn freq(r: u32) -> u32 { return select(r + N - M2, r, r < M); }   // row -> ky mod N
struct Z { re: vec4f, im: vec4f };
`;
const fwdX = (M) => SP(M) + `
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> z: array<Z>;      // [group][y][kx]
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  var re = vec4f(0.); var im = vec4f(0.); let row = (g.z * N + g.y) * N;
  for (var i = 0u; i < N; i++) { let t = tw[(i * g.x) & (N - 1u)]; let v = x[row + i]; re += v * t.x; im -= v * t.y; }
  z[(g.z * N + g.y) * M + g.x] = Z(re, im);
}`;
const fwdY = (M) => SP(M) + `
@group(0) @binding(0) var<storage, read> a: array<Z>;
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> z: array<Z>;      // [group][row][kx]
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  var re = vec4f(0.); var im = vec4f(0.); let f = freq(g.y);
  for (var i = 0u; i < N; i++) { let t = tw[(i * f) & (N - 1u)]; let v = a[(g.z * N + i) * M + g.x];
    re += v.re * t.x + v.im * t.y; im += v.im * t.x - v.re * t.y; }
  z[(g.z * M2 + g.y) * M + g.x] = Z(re, im);
}`;
const mul = (M, G) => SP(M) + `
struct W { re: mat4x4f, im: mat4x4f };
@group(0) @binding(0) var<storage, read> a: array<Z>;
@group(0) @binding(1) var<storage, read> w: array<W>;            // [row][kx][out][in]
@group(0) @binding(2) var<storage, read_write> z: array<Z>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  var re = vec4f(0.); var im = vec4f(0.); let at = g.y * M + g.x; let wi = (at * ${G}u + g.z) * ${G}u;
  for (var c = 0u; c < ${G}u; c++) { let v = a[c * M2 * M + at]; let q = w[wi + c];
    re += q.re * v.re - q.im * v.im; im += q.re * v.im + q.im * v.re; }
  z[g.z * M2 * M + at] = Z(re, im);
}`;
const invY = (M) => SP(M) + `
@group(0) @binding(0) var<storage, read> a: array<Z>;
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> z: array<Z>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  var re = vec4f(0.); var im = vec4f(0.);
  for (var r = 0u; r < M2; r++) { let t = tw[(freq(r) * g.y) & (N - 1u)]; let v = a[(g.z * M2 + r) * M + g.x];
    re += v.re * t.x - v.im * t.y; im += v.im * t.x + v.re * t.y; }
  z[(g.z * N + g.y) * M + g.x] = Z(re, im);
}`;
// inverse transform along x, 3x3 convolution, gate and residual in one pass
const finish = (M, G) => SP(M) + `
@group(0) @binding(0) var<storage, read> z: array<Z>;
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;
@group(0) @binding(2) var<storage, read> x: array<vec4f>;
@group(0) @binding(3) var<storage, read> w: array<mat4x4f>;
@group(0) @binding(4) var<storage, read> gate: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4f>;
@group(0) @binding(6) var<uniform> u: P;                         // a.x: layer
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let row = (g.z * N + g.y) * M; var s = .5 * z[row].re;
  for (var f = 1u; f < M; f++) { let t = tw[(f * g.x) & (N - 1u)]; let v = z[row + f]; s += v.re * t.x - v.im * t.y; }
  s *= ${2 / (N * N)};
  for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
    let xx = i32(g.x) + i - 1; let yy = i32(g.y) + j - 1;
    if (xx < 0 || yy < 0 || xx >= NI || yy >= NI) { continue; }
    let at = u32(yy) * N + u32(xx); let wi = (g.z * 9u + u32(j * 3 + i)) * ${G}u;
    for (var c = 0u; c < ${G}u; c++) { s += w[wi + c] * x[c * N * N + at]; }
  } }
  let o = g.z * N * N + g.y * N + g.x;
  y[o] = x[o] + (1. + gate[(u32(u.a.x) + 1u) * ${G}u * N * N + o]) * s;
}`;

const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
export function unpack(b64, type = "f32") {
  const b = bytes(b64).buffer;
  if (type === "f32") return new Float32Array(b);
  const h = new Uint16Array(b), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 31, m = h[i] & 1023;
    out[i] = s * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024));
  }
  return out;
}

/** Solver coefficients from an air mask and an admittance map (both Float32Array N*N). */
export function coefficients(air, beta) {
  const k = new Float32Array(N * N * 4);
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    const i = y * N + x;
    if (!air[i]) continue;
    let n = 0, b = 0;
    for (const j of [i - 1, i + 1, i - N, i + N]) { if (air[j]) n++; else b += beta[j]; }
    const a = 0.5 * L * b;
    k.set([(2 - 0.5 * n) / (1 + a), 0.5 / (1 + a), (1 - a) / (1 + a), 1], i * 4);
  }
  return k;
}

/** Per cell: w_p, w_q, the uniform q shift that raises Q by one, and 1 in air. */
export function flowWeights(air, beta) {
  const f = new Float32Array(N * N * 4); let sum = 0;
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    const i = y * N + x;
    if (!air[i]) continue;
    let b = 0;
    for (const j of [i - 1, i + 1, i - N, i + N]) if (!air[j]) b += beta[j];
    const a = 0.5 * L * b;
    f[i * 4] = 2 * a; f[i * 4 + 1] = L * (1 - a); f[i * 4 + 2] = 1; f[i * 4 + 3] = 1; sum += L * (1 - a);
  }
  for (let i = 0; i < N * N; i++) f[i * 4 + 2] /= sum || 1;
  return f;
}

export class Engine {
  static async create(weights) {
    if (!navigator.gpu) throw new Error("no-webgpu");
    const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!ad) throw new Error("no-webgpu");
    const dev = await ad.requestDevice();
    const e = new Engine(dev, weights);
    dev.pushErrorScope("validation");
    e.setup();
    const err = await dev.popErrorScope();
    if (err) throw new Error(err.message);
    return e;
  }

  constructor(dev, weights) {
    this.dev = dev; this.w = weights; this.cfg = weights.cfg;
    this.G = this.cfg.width / 4; this.H = this.cfg.hidden / 4; this.M = this.cfg.modes; this.D = this.cfg.depth;
    this.groups = new Map(); this.ids = 0; this.ucount = 0;
  }

  buf(size, data) {
    const b = this.dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (data) this.dev.queue.writeBuffer(b, 0, data);
    b.uid = this.ids++;
    return b;
  }
  pipe(code) {
    const module = this.dev.createShaderModule({ code });
    const p = this.dev.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
    p.uid = this.ids++;
    return p;
  }
  state() { return this.buf(N * N * 8); }

  setup() {
    const { G, H, M, D } = this, T = this.w.tensors, n2 = N * N;
    const tw = new Float32Array(2 * N);
    for (let i = 0; i < N; i++) { tw[2 * i] = Math.cos(2 * Math.PI * i / N); tw[2 * i + 1] = Math.sin(2 * Math.PI * i / N); }
    this.tw = this.buf(tw.byteLength, tw);
    const up = (a) => this.buf(a.byteLength, a);
    this.enc = this.w.encoder.map((l, i) => ({
      pipe: this.pipe(conv(l.in / 4, l.out / 4, l.size, l.dilation, l.act)), w: up(T[`enc${i}.w`]), b: up(T[`enc${i}.b`]),
      out: this.buf(n2 * l.out * 4), groups: l.out / 4,
    }));
    this.features = this.buf(n2 * 16);
    this.gates = this.enc.at(-1).out;
    this.liftW = up(T["lift"]); this.headW = up(T["head"]);
    this.spec = []; this.loc = [];
    for (let i = 0; i < D; i++) { this.spec.push(up(T[`spec${i}`])); this.loc.push(up(T[`loc${i}`])); }
    this.p = {
      fdtd: this.pipe(FDTD), flow: this.pipe(FLOW), fix: this.pipe(FIX), mix: this.pipe(MIX), lift: this.pipe(lift(G)), head: this.pipe(head(G)),
      fx: this.pipe(fwdX(M)), fy: this.pipe(fwdY(M)), mul: this.pipe(mul(M, G)), iy: this.pipe(invY(M)), fin: this.pipe(finish(M, G)),
    };
    this.h = [this.buf(n2 * G * 16), this.buf(n2 * G * 16)];
    this.zx = this.buf(N * M * G * 32); this.zy = this.buf(2 * M * M * G * 32);
    this.zw = this.buf(2 * M * M * G * 32); this.zi = this.buf(N * M * G * 32);
    this.k = this.buf(n2 * 16);
    this.zero = this.state(); this.flowW = this.buf(n2 * 16); this.rows = this.buf(2 * N * 16);
    this.UMAX = 4096;
    this.ub = this.dev.createBuffer({ size: this.UMAX * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.layerU = [];
    for (let i = 0; i < Math.max(D, 2); i++) {
      const b = this.dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.dev.queue.writeBuffer(b, 0, new Float32Array([i, 0, 0, 0, 0, 0, 0, 0])); b.uid = this.ids++;
      this.layerU.push(b);
    }
  }

  // --- command recording -------------------------------------------------
  begin() { this.enc_ = this.dev.createCommandEncoder(); this.pass = this.enc_.beginComputePass(); }
  end() { this.pass.end(); this.dev.queue.submit([this.enc_.finish()]); this.enc_ = this.pass = null; }
  uniform(v) {
    const at = (this.ucount++ % this.UMAX) * 256, d = new Float32Array(8); d.set(v);
    this.dev.queue.writeBuffer(this.ub, at, d);
    return { buffer: this.ub, offset: at, size: 32 };
  }
  run(pipe, res, x, y = 1, z = 1) {
    // bind groups made only of fixed buffers are cached
    const fixed = res.every((r) => r.uid !== undefined), key = fixed && pipe.uid + ":" + res.map((r) => r.uid).join();
    let g = fixed && this.groups.get(key);
    if (!g) {
      g = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: res.map((r, i) => ({ binding: i, resource: r.uid !== undefined ? { buffer: r } : r })) });
      if (fixed) this.groups.set(key, g);
    }
    this.pass.setPipeline(pipe); this.pass.setBindGroup(0, g); this.pass.dispatchWorkgroups(x, y, z);
  }

  // --- operations (call between begin and end) ----------------------------
  /** One solver step. force: [x, y, sigma, amplitude] added to the new pressure. */
  solverStep(src, dst, force = [0, 0, 1, 0]) { this.run(this.p.fdtd, [src, dst, this.k, this.uniform(force)], N / 8, N / 8); }
  mix(dst, keep, one, a, two, b, pulse = [0, 0, 1, 0]) {
    this.run(this.p.mix, [one, two, dst, this.k, this.uniform([keep, a, b, 0, ...pulse])], N * N / 64);
  }
  encodeRoom() {
    let x = this.features;
    for (const l of this.enc) { this.run(l.pipe, [x, l.w, l.b, l.out], N / 8, N / 8, l.groups); x = l.out; }
  }
  /** One network step: STEPS solver steps at once. src and dst may be the same buffer. */
  operatorStep(src, dst) {
    const { G, M } = this, n = N / 8, m = Math.ceil(M / 8), m2 = Math.ceil(2 * M / 8);
    const keep = this.cfg.conserve;
    if (keep) this.run(this.p.flow, [src, this.flowW, this.rows, this.layerU[0]], N / 8);
    this.run(this.p.lift, [src, this.liftW, this.gates, this.h[0]], n, n, G);
    for (let i = 0; i < this.D; i++) {
      const a = this.h[i & 1], b = this.h[1 - (i & 1)];
      this.run(this.p.fx, [a, this.tw, this.zx], m, n, G);
      this.run(this.p.fy, [this.zx, this.tw, this.zy], m, m2, G);
      this.run(this.p.mul, [this.zy, this.spec[i], this.zw], m, m2, G);
      this.run(this.p.iy, [this.zw, this.tw, this.zi], m, n, G);
      this.run(this.p.fin, [this.zi, this.tw, a, this.loc[i], this.gates, b, this.layerU[i]], n, n, G);
    }
    this.run(this.p.head, [this.h[this.D & 1], this.headW, this.k, dst], n, n);
    if (keep) {
      this.run(this.p.flow, [dst, this.flowW, this.rows, this.layerU[1]], N / 8);
      this.run(this.p.fix, [this.rows, this.flowW, dst], N * N / 64);
    }
  }

  setRoom(air, beta) {
    const f = new Float32Array(N * N * 4);
    for (let i = 0; i < N * N; i++) if (!air[i]) f.set([1, beta[i], Math.log10(Math.max(beta[i], 1e-3)) / 3, 0], i * 4);
    this.dev.queue.writeBuffer(this.features, 0, f);
    this.dev.queue.writeBuffer(this.k, 0, coefficients(air, beta));
    this.dev.queue.writeBuffer(this.flowW, 0, flowWeights(air, beta));
  }

  async read(b, size = b.size) {
    const r = this.dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const c = this.dev.createCommandEncoder(); c.copyBufferToBuffer(b, 0, r, 0, size); this.dev.queue.submit([c.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(r.getMappedRange().slice(0)); r.destroy();
    return out;
  }
}

/**
 * A running simulation. The operator jumps STEPS solver steps at a time; RING states
 * staggered by SUB steps give one new frame per network evaluation. After an edit the solver
 * fills the ring (at most STEPS - SUB steps); from then on only the operator advances it.
 * A steady tone is added through its response to one window, which is exact by linearity.
 */
export class Simulation {
  constructor(e) {
    this.e = e; this.ring = Array.from({ length: RING }, () => e.state());
    this.ref = [e.state(), e.state()]; this.tmp = [e.state(), e.state()];
    this.rc = [e.state(), e.state()]; this.rs = [e.state(), e.state()];
    this.n = 0; this.i = 0; this.r = 0; this.tone = null; this.track = true;
  }
  get view() { return this.ring[this.i]; }
  get truth() { return this.ref[this.r]; }
  force(n, phase = Math.sin) {
    const t = this.tone;
    return t ? [t.x, t.y, 3.5, t.amp * phase(t.omega * n)] : undefined;
  }
  setTone(t) { this.tone = t; }
  /** Apply an edit: optional pulse {x, y, sigma, amp} or clear, then refill the ring. */
  edit({ pulse, clear, encode } = {}) {
    const e = this.e, q = pulse ? [pulse.x, pulse.y, pulse.sigma, pulse.amp] : undefined, keep = clear ? 0 : 1;
    e.begin();
    if (encode) e.encodeRoom();
    if (clear) { e.mix(this.view, 0, e.zero, 0, e.zero, 0); e.mix(this.truth, 0, e.zero, 0, e.zero, 0); }
    e.mix(this.view, keep, e.zero, 0, e.zero, 0, q);
    e.mix(this.truth, keep, e.zero, 0, e.zero, 0, q);
    let [a, b] = this.tmp;
    e.mix(a, 0, this.view, 1, e.zero, 0);
    for (let j = 1; j < RING; j++) {
      for (let s = 0; s < SUB; s++) { e.solverStep(a, b, this.force(this.n + (j - 1) * SUB + s + 1)); [a, b] = [b, a]; }
      e.mix(this.ring[(this.i + j) % RING], 0, a, 1, e.zero, 0);
    }
    if (this.tone) for (const [pair, f] of [[this.rc, Math.cos], [this.rs, Math.sin]]) {
      e.mix(pair[0], 0, e.zero, 0, e.zero, 0);
      for (let s = 0; s < STEPS; s++) e.solverStep(pair[s & 1], pair[1 - (s & 1)], this.force(s + 1, f));
    }
    e.end();
  }
  /** Advance the picture by SUB solver steps with one network evaluation. */
  frame() {
    const e = this.e, s = this.view;
    e.begin();
    e.operatorStep(s, s);
    if (this.tone) { const p = this.tone.omega * this.n; e.mix(s, 1, this.rc[0], Math.sin(p), this.rs[0], Math.cos(p)); }
    if (this.track) for (let j = 0; j < SUB; j++) { e.solverStep(this.ref[this.r], this.ref[1 - this.r], this.force(this.n + j + 1)); this.r = 1 - this.r; }
    e.end();
    this.n += SUB; this.i = (this.i + 1) % RING;
  }
  /** Relative L2 error of the shown state against the solver. */
  async error() {
    const [a, b] = await Promise.all([this.e.read(this.view), this.e.read(this.truth)]);
    let d = 0, t = 0;
    for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; t += b[i] ** 2; }
    return { rel: t > 1e-9 ? Math.sqrt(d / t) : 0, rms: Math.sqrt(t / a.length) };
  }
}

/** Pressure at the microphone after a pulse at the source, from the operator and the solver. */
export async function impulseResponse(e, src, mic, frames, progress = () => {}) {
  const sim = new Simulation(e), at = (Math.round(mic.y) * N + Math.round(mic.x)) * 8;
  const out = e.dev.createBuffer({ size: frames * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  sim.edit({ clear: true, pulse: { x: src.x, y: src.y, sigma: 3.5, amp: 1 } });
  for (let f = 0; f < frames; f++) {
    const c = e.dev.createCommandEncoder();
    c.copyBufferToBuffer(sim.view, at, out, f * 8, 4); c.copyBufferToBuffer(sim.truth, at, out, f * 8 + 4, 4);
    e.dev.queue.submit([c.finish()]);
    sim.frame();
    if (f % 64 === 63) { await e.dev.queue.onSubmittedWorkDone(); progress(f / frames); }
  }
  await out.mapAsync(GPUMapMode.READ);
  const d = new Float32Array(out.getMappedRange().slice(0)); out.destroy();
  for (const b of [...sim.ring, ...sim.ref, ...sim.tmp, ...sim.rc, ...sim.rs]) b.destroy();
  e.groups.clear();
  return { fno: d.filter((_, i) => i % 2 === 0), fdtd: d.filter((_, i) => i % 2 === 1) };
}

export { N, STEPS, SUB, RING, L };
