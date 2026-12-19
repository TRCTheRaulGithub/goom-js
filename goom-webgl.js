// ============================================================================
// GOOM 2K4 — 1:1 ENGINE (RYAN CIRCELLI RE) + WEBGL2 FULL-RES RENDERER (PART 1/6)
// x87 Math, FPU Rounding, MSVC Random Table & MMX Saturating DrawLine
// ============================================================================

const f32 = Math.fround;

function ftol(v) {
  return (v > -2147483649 && v < 2147483648) ? Math.trunc(v) : -2147483648;
}

const SPLIT = 134217729;
const C1 = 1.5707963267341256;
const C2 = 6.077100506303966e-11;

function fma(a, b, c) {
  return a * b + c;
}

function twoSum(a, b, o) {
  const s = a + b, bb = s - a;
  o[0] = s;
  o[1] = (a - (s - bb)) + (b - bb);
}

function twoProd(a, b, o) {
  const p = a * b;
  const t = SPLIT * a, ah = t - (t - a), al = a - ah;
  const u = SPLIT * b, bh = u - (u - b), bl = b - bh;
  o[0] = p;
  o[1] = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

const U_DD = new Float64Array(2);
function mulDD(ah, al, bh, bl, o) {
  twoProd(ah, bh, U_DD);
  const lo = U_DD[1] + (ah * bl + al * bh);
  twoSum(U_DD[0], lo, o);
}

function addDD(ah, al, bh, bl, o) {
  twoSum(ah, bh, U_DD);
  const lo = U_DD[1] + al + bl;
  twoSum(U_DD[0], lo, o);
}

const BITS = new Float64Array(1);
const W_BITS = new Uint32Array(BITS.buffer);
function round64(hi, lo, o) {
  if (hi === 0) { o[0] = 0; o[1] = 0; return; }
  BITS[0] = hi;
  let e = ((W_BITS[1] >>> 20) & 0x7ff) - 1023;
  if (W_BITS[0] === 0 && (W_BITS[1] & 0xfffff) === 0 && (lo < 0) !== (hi < 0)) e--;
  const g = Math.pow(2, e - 63);
  const q = lo / g;
  let n = Math.round(q);
  if (n - q === 0.5 && (n & 1)) n--;
  o[0] = hi;
  o[1] = n * g;
}

const R_SC = new Float64Array(2), S2_SC = new Float64Array(2), TT_SC = new Float64Array(2), SUM_SC = new Float64Array(2);
function sincos87(x, out) {
  let k = 0, rh = x, rl = 0;
  if (Math.abs(x) > 0.7853981633974483) {
    k = Math.round(x * 0.6366197723675814);
    twoSum(x, -k * C1, R_SC);
    twoSum(R_SC[0], -k * C2, TT_SC);
    twoSum(TT_SC[0], TT_SC[1] + R_SC[1], R_SC);
    rh = R_SC[0]; rl = R_SC[1];
  }
  mulDD(rh, rl, rh, rl, S2_SC);
  const r2h = S2_SC[0], r2l = S2_SC[1];
  let th = rh, tl = rl, sh = rh, sl = rl;
  for (let n = 1; n < 16; n++) {
    mulDD(th, tl, r2h, r2l, TT_SC);
    const d = -(2 * n) * (2 * n + 1);
    th = TT_SC[0] / d;
    tl = (fma(-th, d, TT_SC[0]) + TT_SC[1]) / d;
    addDD(sh, sl, th, tl, SUM_SC);
    sh = SUM_SC[0]; sl = SUM_SC[1];
  }
  let ch = 1, cl = 0;
  th = 1; tl = 0;
  for (let n = 1; n < 16; n++) {
    mulDD(th, tl, r2h, r2l, TT_SC);
    const d2 = -(2 * n - 1) * (2 * n);
    th = TT_SC[0] / d2;
    tl = (fma(-th, d2, TT_SC[0]) + TT_SC[1]) / d2;
    addDD(ch, cl, th, tl, SUM_SC);
    ch = SUM_SC[0]; cl = SUM_SC[1];
  }
  const q = ((k % 4) + 4) % 4;
  let a, b, c2, d3;
  if (q === 0) { a = sh; b = sl; c2 = ch; d3 = cl; }
  else if (q === 1) { a = ch; b = cl; c2 = -sh; d3 = -sl; }
  else if (q === 2) { a = -sh; b = -sl; c2 = -ch; d3 = -cl; }
  else { a = -ch; b = -cl; c2 = sh; d3 = sl; }
  round64(a, b, R_SC); out[0] = R_SC[0]; out[1] = R_SC[1];
  round64(c2, d3, R_SC); out[2] = R_SC[0]; out[3] = R_SC[1];
}

function mulExt(m, hi, lo) {
  return lo === 0 ? m * hi : fma(m, hi, m * lo);
}

const SC_FPU = new Float64Array(4);
const F_R24 = new Float32Array(1), I_R24 = new Int32Array(F_R24.buffer);
function round24(hi, lo) {
  const r = f32(hi);
  if (lo === 0 || r === hi) return r;
  F_R24[0] = r;
  I_R24[0] += (hi > r) === (r > 0) ? 1 : -1;
  const n = F_R24[0];
  if (n - hi !== hi - r) return r;
  return (lo > 0) === (n > r) ? n : r;
}

function sinMul(a, m) { sincos87(a, SC_FPU); return mulExt(m, SC_FPU[0], SC_FPU[1]); }
function cosMul(a, m) { sincos87(a, SC_FPU); return mulExt(m, SC_FPU[2], SC_FPU[3]); }
function sin87f(a) { sincos87(a, SC_FPU); return round24(SC_FPU[0], SC_FPU[1]); }
function cos87f(a) { sincos87(a, SC_FPU); return round24(SC_FPU[2], SC_FPU[3]); }
function log10_87(x) { return Math.log10(x); }

function exp87(t) {
  let k = Math.round(t);
  if (k - t === 0.5 && (k & 1)) k--;
  return Math.pow(2, t - k) * Math.pow(2, k);
}

class Crt {
  constructor() { this.hold = 1; }
  srand(s) { this.hold = s >>> 0; }
  rand() {
    this.hold = (Math.imul(this.hold, 214013) + 2531011) >>> 0;
    return (this.hold >>> 16) & 0x7fff;
  }
}

class GoomRandom {
  constructor() {
    this.tab = new Int32Array(65536);
    this.pos = 1;
  }
  init(crt, seed) {
    crt.srand(seed);
    this.pos = 1;
    for (let i = 0; i < 65536; i++) {
      const a = crt.rand(), b = crt.rand();
      this.tab[this.pos] = ((a * 65536 + b) / 127) | 0;
      this.pos = (this.pos + 1) & 0xffff;
    }
  }
  irand(n) { this.pos = (this.pos + 1) & 0xffff; return this.tab[this.pos] % n; }
  raw() { this.pos = (this.pos + 1) & 0xffff; return this.tab[this.pos]; }
}

function addSat(p, c) {
  const lo = (p & 0xff00ff) + (c & 0xff00ff);
  const hi = ((p >>> 8) & 0xff00ff) + ((c >>> 8) & 0xff00ff);
  const ol = lo & 0x1000100, oh = hi & 0x1000100;
  return ((((lo | (ol - (ol >>> 8))) & 0xff00ff) | (((hi | (oh - (oh >>> 8))) & 0xff00ff) << 8)) >>> 0);
}

function drawLine(data, x1, y1, x2, y2, col, screenx, screeny) {
  if (y1 < 0 || y2 < 0 || x1 < 0 || x2 < 0 || y1 >= screeny || y2 >= screeny || x1 >= screenx || x2 >= screenx) return;
  let dx = x2 - x1, dy = y2 - y1;
  if (x1 >= x2) {
    let t = x1; x1 = x2; x2 = t;
    t = y1; y1 = y2; y2 = t;
    dx = x2 - x1; dy = y2 - y1;
  }
  if (dx === 0) {
    if (y1 < y2) {
      for (let y = y1, p = screenx * y1 + x1; y <= y2; y++, p += screenx) data[p] = addSat(data[p], col);
    } else {
      for (let y = y2, p = screenx * y2 + x1; y <= y1; y++, p += screenx) data[p] = addSat(data[p], col);
    }
    return;
  }
  if (dy === 0) {
    if (x1 < x2) {
      for (let x = x1, p = screenx * y1 + x1; x <= x2; x++, p++) data[p] = addSat(data[p], col);
    } else {
      for (let x = x2, p = screenx * y1 + x2; x <= x1; x++, p++) data[p] = addSat(data[p], col);
    }
    return;
  }
  if (y2 > y1) {
    if (dy > dx) {
      const step = ((dx << 16) / dy) | 0;
      let xx = x1 << 16;
      for (let y = y1; y <= y2; y++, xx += step) { const p = screenx * y + (xx >> 16); data[p] = addSat(data[p], col); }
    } else {
      const step = ((dy << 16) / dx) | 0;
      let yy = y1 << 16;
      for (let x = x1; x <= x2; x++, yy += step) { const p = (yy >> 16) * screenx + x; data[p] = addSat(data[p], col); }
    }
  } else {
    const ndy = -dy;
    if (ndy > dx) {
      const step = ((dx << 16) / ndy) | 0;
      let xx = (x1 + 1) << 16;
      for (let y = y1; y >= y2; y--, xx += step) { const p = screenx * y + (xx >> 16); data[p] = addSat(data[p], col); }
    } else {
      const step = ((dy << 16) / dx) | 0;
      let yy = y1 << 16;
      for (let x = x1; x <= x2; x++, yy += step) { const p = (yy >> 16) * screenx + x; data[p] = addSat(data[p], col); }
    }
  }
}

// ============================================================================
// PART 2/6: SOUND INFO, CONVOLVE FLASH & SCOPE LINES
// ============================================================================

class SoundInfo {
  constructor() {
    this.timeSinceLastGoom = 0;
    this.goomPower = 0;
    this.timeSinceLastBigGoom = 0;
    this.volume = 0;
    this.samples = new Int16Array(1024);
    this.goomLimit = 1.0;
    this.bigGoomLimit = 0;
    this.accelvar = 0;
    this.speedvar = 0;
    this.allTimesMax = 1;
    this.totalgoom = 0;
    this.provMax = 0;
    this.cycle = 0;
    this.volumeP = 0;
    this.speedP = 0;
    this.accelP = 0;
    this.goomLimitP = 0;
    this.goomPowerP = 0;
    this.lastGoomP = 0;
    this.lastBigGoomP = 0;
    this.biggoomSpeedLimit = 10;
    this.biggoomFactor = 10;
  }

  evaluate(data) {
    let inc = 0;
    for (let i = 0; i < 512; i += 2) if (data[i] > inc) inc = data[i];
    if (inc > this.allTimesMax) this.allTimesMax = inc;
    const incvar = inc / this.allTimesMax;
    this.volume = f32(incvar);
    const prevAccel = this.accelvar;
    this.samples.set(data);
    this.accelvar = f32(incvar);
    if (!(this.speedvar <= 1.0)) this.speedvar = 1.0;
    let difaccel;
    if (this.speedvar < 0.10000000149011612) difaccel = 1.0 - this.speedvar;
    else if (this.speedvar < 0.30000001192092896) difaccel = 0.8999999761581421 - (this.speedvar - 0.10000000149011612) * 0.5;
    else difaccel = 0.800000011920929 - (this.speedvar - 0.30000001192092896) * 0.25;
    this.accelvar = f32(difaccel * incvar);
    const a95 = this.accelvar * 0.949999988079071;
    this.accelvar = f32(a95);
    if (a95 < 0) this.accelvar = 0;
    let d = this.accelvar - prevAccel;
    if (d < 0) d = -d;
    const sp = (d * 0.5 + this.speedvar) * 0.4950000047683716;
    this.speedvar = f32(sp);
    if (sp < 0) this.speedvar = 0;
    if (!(this.speedvar <= 1.0)) this.speedvar = 1.0;
    this.timeSinceLastGoom++;
    this.cycle++;
    this.timeSinceLastBigGoom++;
    if (this.biggoomSpeedLimit * 0.009999999776482582 < this.speedvar && this.accelvar > this.bigGoomLimit
      && this.timeSinceLastBigGoom > 100) this.timeSinceLastBigGoom = 0;
    if (this.accelvar > this.goomLimit) {
      this.timeSinceLastGoom = 0;
      this.totalgoom++;
      this.goomPower = f32(this.accelvar - this.goomLimit);
    }
    if (this.accelvar > this.provMax) this.provMax = this.accelvar;
    if (!(this.goomLimit <= 1.0)) this.goomLimit = 1.0;
    if (this.cycle % 64 === 0) {
      if (this.speedvar < 0.009999999776482582) this.goomLimit = f32(this.goomLimit * 0.91);
      if (this.totalgoom > 4) this.goomLimit = f32(this.goomLimit + 0.02);
      if (this.totalgoom > 7) this.goomLimit = f32(this.goomLimit * 1.0299999713897705 + 0.03);
      if (this.totalgoom > 16) this.goomLimit = f32(this.goomLimit * 1.0499999523162842 + 0.04);
      if (this.totalgoom === 0) this.goomLimit = f32(this.provMax - 0.02);
      if (this.totalgoom === 1 && this.goomLimit > 0.02) this.goomLimit = f32(this.goomLimit - 0.01);
      this.totalgoom = 0;
      this.provMax = 0;
      this.bigGoomLimit = f32((this.biggoomFactor * 0.0020000000949949026 + 1.0) * this.goomLimit);
    }
    this.volumeP = f32(incvar);
    this.speedP = f32(this.speedvar * 4.0);
    this.accelP = this.accelvar;
    this.goomLimitP = this.goomLimit;
    this.goomPowerP = this.goomPower;
    this.lastGoomP = f32(1.0 - this.timeSinceLastGoom * 0.05000000074505806);
    this.lastBigGoomP = f32(1.0 - this.timeSinceLastBigGoom * 0.02500000037252903);
  }
}

const LUT_CONV = new Int32Array(256);
function createOutputWithBrightness(src, dst, n, iff) {
  if (iff === 256) { dst.set(src.subarray(0, n)); return; }
  const L = LUT_CONV;
  for (let v = 0; v < 256; v++) { const x = (v * iff) >> 8; L[v] = (x & ~255) ? 255 : x; }
  for (let i = n - 2; i >= 0; i--) {
    const s = src[i];
    dst[i] = (L[s & 255] | (L[(s >>> 8) & 255] << 8) | (L[(s >>> 16) & 255] << 16) | (L[s >>> 24] << 24)) >>> 0;
  }
}

class Convolve {
  constructor() {
    this.brightness = 100.0;
    this.flashIntensity = 100.0;
    this.factor = 0.5;
  }
  apply(src, dst, n, snd) {
    const iff = ftol((this.factor * this.flashIntensity + this.brightness) * 0.009999999776482582 * 256.0);
    const goom = snd.lastGoomP;
    let factor = this.factor;
    if (f32(0.8) < goom) factor = f32(f32(snd.goomPowerP * 1.5) + factor);
    this.factor = f32(factor * f32(0.96));
    createOutputWithBrightness(src, dst, n, iff);
  }
}

const GML_CIRCLE = 0, GML_HLINE = 1, GML_VLINE = 2;

function lineColor(c) {
  switch (c) {
    case 0: return 0xdc8c28;
    case 1: return 0xe6780a;
    case 2: return 0xeca028;
    case 3: return 0xfc780a;
    case 4: return 0x50c80a;
    case 5: return 0x501efa;
    case 6: return 5;
    default: return 0;
  }
}

const SC_LINE = new Float64Array(4);
function genline(id, param, p, rx, ry) {
  if (id === GML_CIRCLE) {
    const cx = rx * 0.5, cy = ry * 0.5;
    for (let i = 0; i < 512; i++) {
      const a = i * 0.012271846303085117;
      sincos87(a, SC_LINE);
      p[i * 3 + 2] = a;
      p[i * 3] = f32(mulExt(param, SC_LINE[2], SC_LINE[3]) + cx);
      p[i * 3 + 1] = f32(mulExt(param, SC_LINE[0], SC_LINE[1]) + cy);
    }
  } else if (id === GML_HLINE) {
    for (let i = 0; i < 512; i++) {
      p[i * 3] = i * rx * 0.001953125;
      p[i * 3 + 1] = param;
      p[i * 3 + 2] = 1.5707963705062866;
    }
  } else if (id === GML_VLINE) {
    for (let i = 0; i < 512; i++) {
      p[i * 3] = param;
      p[i * 3 + 1] = i * ry * 0.001953125;
      p[i * 3 + 2] = 0;
    }
  }
}

function lightenByte(v, power) {
  const t = log10_87(power) * v * 0.5;
  if (t <= 0) return 0;
  const i = ftol(t);
  return i > 255 ? 255 : i < 0 ? 0 : i;
}

function lighten(c, power) {
  return (lightenByte(c & 255, power) | (lightenByte((c >>> 8) & 255, power) << 8)

    | (lightenByte((c >>> 16) & 255, power) << 16) | (lightenByte(c >>> 24, power) << 24)) >>> 0;
}

class GMLine {
  constructor(rnd, rx, ry, IDsrc, paramS, coulS, IDdest, paramD, coulD) {
    this.rnd = rnd;
    this.points = new Float32Array(512 * 3);
    this.points2 = new Float32Array(512 * 3);
    this.IDdest = IDdest;
    this.param = paramD;
    this.amplitudeF = 1.0;
    this.amplitude = 1.0;
    this.color = lineColor(coulS);
    this.color2 = lineColor(coulD);
    this.screenX = rx;
    this.screenY = ry;
    this.power = 0;
    this.powinc = f32(0.01);
    this.cacheA = new Float32Array(512).fill(NaN);
    this.cacheC = new Float64Array(512);
    this.cacheS = new Float64Array(512);
    genline(IDsrc, paramS, this.points, rx, ry);
    genline(IDdest, paramD, this.points2, rx, ry);
    this.switchTo(IDdest, paramD, 1.0, coulD);
  }

  setRes(rx, ry) {
    this.screenX = rx; this.screenY = ry;
    genline(this.IDdest, this.param, this.points2, rx, ry);
  }

  switchTo(IDdest, param, amplitude, col) {
    genline(IDdest, param, this.points2, this.screenX, this.screenY);
    this.IDdest = IDdest;
    this.param = param;
    this.amplitudeF = amplitude;
    this.color2 = lineColor(col);
  }

  move() {
    const p = this.points, q = this.points2;
    for (let i = 0; i < 512 * 3; i++) p[i] = (p[i] * 39.0 + q[i]) * 0.02500000037252903;
    const c = this.color, c2 = this.color2;
    let r = 0;
    for (let k = 0; k < 32; k += 8) {
      const a = (c >>> k) & 255, b = (c2 >>> k) & 255;
      r |= (((a << 6) - a + b) >> 6) << k;
    }
    this.color = r >>> 0;
    const pw = this.power + this.powinc;
    this.power = f32(pw);
    if (pw < 1.100000023841858) {
      this.power = 1.100000023841858;
      this.powinc = f32((this.rnd.irand(20) + 10) * 0.0033333334140479565);
    }
    if (this.power > 17.5) {
      this.power = 17.5;
      this.powinc = f32((this.rnd.irand(20) + 10) * -0.0033333334140479565);
    }
    this.amplitude = f32((this.amplitude * 99.0 + this.amplitudeF) * 0.009999999776482582);
  }

  draw(data, off, p) {
    const pts = this.points;
    const color = lighten(this.color, this.power);
    sincos87(pts[2], SC_LINE);
    const cosa = f32(mulExt(0.001, SC_LINE[2], SC_LINE[3])), sina = f32(mulExt(0.001, SC_LINE[0], SC_LINE[1]));
    const d0 = data[off] * this.amplitude;
    let x1 = ftol(cosa * d0 + pts[0]);
    let y1 = ftol(d0 * sina + pts[1]);
    const CA = this.cacheA, CC = this.cacheC, CS = this.cacheS;
    for (let i = 1; i < 512; i++) {
      const d = data[off + i];
      const a = pts[i * 3 + 2];
      if (CA[i] !== a) {
        sincos87(a, SC_LINE);
        CA[i] = a; CC[i] = mulExt(0.001, SC_LINE[2], SC_LINE[3]); CS[i] = mulExt(0.001, SC_LINE[0], SC_LINE[1]);
      }
      const x2 = ftol(CC[i] * this.amplitude * d + pts[i * 3]);
      const y2 = ftol(CS[i] * this.amplitude * d + pts[i * 3 + 1]);
      drawLine(p, x1, y1, x2, y2, color, this.screenX, this.screenY);
      x1 = x2; y1 = y2;
    }
    this.move();
  }
}

// ============================================================================
// PART 3/6: FLYING STARS & 3D TENTACLES
// ============================================================================

const SIN1_STARS = new Float32Array(256), COS1_STARS = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const a = i * 2 * Math.PI / 256;
  SIN1_STARS[i] = Number(Math.sin(a).toPrecision(6));
  COS1_STARS[i] = i === 0 ? 0 : Number(Math.cos(a).toPrecision(6));
}

const STAR_COLORS = new Uint32Array([
  0x1416181a, 0x1419181a, 0x141f181a, 0x1426181a, 0x142a181a, 0x142f181a, 0x1436181a, 0x142f1819,
  0x14261615, 0x13201411, 0x111a100a, 0x0c180508, 0x08100304, 0x00050101, 0x00000000
]);

class Stars {
  constructor(rnd) {
    this.rnd = rnd;
    this.fxMode = 0;
    this.nbStars = 0;
    this.maxStars = 0x1000;
    this.stars = new Float32Array(0x1000 * 8);
    this.minAge = 0;
    this.maxAge = 0;
    this.largest = 99;
    this.smallest = 0x50;
    this.nbStarsLimit = 0x200;
    this.fxModeP = 0;
    this.nbStarsP = 0.5;
  }

  addBomb(mx, my, radius, vage, gravity) {
    if (this.nbStars >= this.maxStars) return;
    const s = this.nbStars++ * 8, S = this.stars, R = this.rnd;
    S[s] = mx; S[s + 1] = my;
    const ro0 = R.irand(100) * radius * 0.009999999776482582;
    const ro = ro0 * (R.irand(100) * 0.009999999776482582 + 1.0);
    const theta = R.irand(256);
    S[s + 2] = ro * COS1_STARS[theta];
    S[s + 3] = ro * SIN1_STARS[theta] - 0.20000000298023224;
    S[s + 4] = 0;
    S[s + 5] = gravity;
    S[s + 6] = 0;
    S[s + 7] = vage < this.minAge ? this.minAge : vage;
  }

  soundEvent(snd, w, h) {
    const R = this.rnd;
    let max = ftol(R.irand(150) * (snd.goomPower + 1.0)) + 100;
    let radius = (R.irand(150) + 50) * (snd.goomPower + 1.0) * 0.0033333334140479565;
    let mx = R.irand(w), my, vage, gravity = 0.019999999552965164;
    switch (this.fxMode) {
      case 0:
        my = R.irand(h);
        vage = f32((1.0 - snd.goomPower) * this.maxAge);
        break;
      case 1: {
        const r = R.irand((w / 3) | 0);
        radius = radius * 1.5;
        vage = 0.0020000000949949026;
        my = -r - ((h / 3) | 0);
        break;
      }
      case 2:
        mx = (w / 2) | 0;
        my = h + 2;
        radius = radius + 1.0;
        vage = 0.0010000000474974513;
        gravity = 0.03999999910593033;
        break;
      default:
        return;
    }
    const fh = h;
    let radiusF = f32(fh * radius * 0.004999999888241291);
    let n = ftol(max * fh * 0.004999999888241291);
    if (snd.timeSinceLastBigGoom < 1) { radiusF = f32(radiusF * 1.5); n += n; }
    for (; n > 0; n--) this.addBomb(mx, my, radiusF, vage, gravity);
  }

  apply(dst, snd, w, h) {
    const R = this.rnd, S = this.stars;
    this.minAge = f32(1.0 - this.largest * 0.009999999776482582);
    this.maxAge = f32(1.0 - this.smallest * 0.009999999776482582);
    this.nbStarsP = f32(this.nbStars / this.maxStars);
    this.maxStars = this.nbStarsLimit;
    this.fxMode = this.fxModeP;
    if (snd.timeSinceLastGoom < 1) {
      this.soundEvent(snd, w, h);
      if (R.irand(20) === 1) this.fxModeP = R.irand(9);
    }
    for (let i = 0; i < this.nbStars; i++) {
      const s = i * 8;
      S[s] = S[s] + S[s + 2];
      S[s + 1] = S[s + 1] + S[s + 3];
      S[s + 2] = S[s + 4] + S[s + 2];
      S[s + 3] = S[s + 5] + S[s + 3];
      S[s + 6] = S[s + 7] + S[s + 6];
      if (S[s + 6] < 15.0) {
        const col = STAR_COLORS[ftol(S[s + 6])];
        drawLine(dst, ftol(S[s]), ftol(S[s + 1]), ftol(S[s] - S[s + 2] * 6.0), ftol(S[s + 1] - S[s + 3] * 6.0), col, w, h);
        drawLine(dst, ftol(S[s]), ftol(S[s + 1]), ftol(S[s] - S[s + 2] * 2), ftol(S[s + 1] - S[s + 3] * 2), col, w, h);
      }
    }
    for (let i = 0; i < this.nbStars;) {
      const s = i * 8;
      if (w + 64 < S[s] || (!(S[s + 3] < 0) && h < S[s + 1] - S[s + 3] * 16.0) || S[s] < -64.0 || !(S[s + 6] < 15.0)) {
        S.copyWithin(s, (this.nbStars - 1) * 8, this.nbStars * 8);
        this.nbStars--;
      } else {
        i++;
      }
    }
  }
}

const SC_GRID = new Float64Array(4);
class Grid3d {
  constructor(sizex, defx, sizez, defz, cx, cy, cz) {
    this.nbvertex = defx * defz;
    this.vertex = new Float32Array(this.nbvertex * 3);
    this.svertex = new Float32Array(this.nbvertex * 3);
    this.proj = new Int32Array(this.nbvertex * 2);
    this.defx = defx; this.sizex = sizex; this.defz = defz; this.sizez = sizez;
    this.cx = cx; this.cy = cy; this.cz = cz;
    this.mode = 0;
    for (let z = defz - 1; z >= 0; z--) {
      const vz = ((z - ((defz / 2) | 0)) * sizez) / defz;
      for (let x = defx - 1; x >= 0; x--) {
        const i = (z * defx + x) * 3;
        this.vertex[i] = ((x - ((defx / 2) | 0)) * sizex) / defx;
        this.vertex[i + 1] = 0;
        this.vertex[i + 2] = vz;
      }
    }
  }

  update(angle, vals, dist) {
    const V = this.vertex, S = this.svertex, n = this.nbvertex, defx = this.defx;
    const cz = f32(this.cz + dist);
    sincos87(angle * 0.23255813121795654, SC_GRID);
    const cy = f32((SC_GRID[0] + SC_GRID[1]) * 2 + this.cy);
    const sina = sin87f(angle), cosa = cos87f(angle);
    if (this.mode === 0) {
      for (let i = 0; i < defx; i++) V[i * 3 + 1] = vals[i] * 0.8 + V[i * 3 + 1] * 0.2;
      for (let i = defx; i < n; i++) {
        V[i * 3 + 1] = V[i * 3 + 1] * 0.2549999952316284;
        V[i * 3 + 1] = V[(i - defx) * 3 + 1] * 0.7770000100135803 + V[i * 3 + 1];
      }
    }
    for (let i = 0; i < n * 3; i += 3) {
      S[i] = sina * V[i] - cosa * V[i + 2];
      S[i + 2] = sina * V[i + 2] + cosa * V[i];
      S[i + 1] = V[i + 1];
      S[i] = this.cx + S[i];
      S[i + 1] = cy + S[i + 1];
      S[i + 2] = cz + S[i + 2];
    }
  }

  draw(a, ca, b, cb, dist, W, H) {
    const S = this.svertex, n = this.nbvertex, P = this.proj;
    const fd = dist * (W / 600.0);
    for (let i = 0; i < n; i++) {
      const z = S[i * 3 + 2];
      if (!(z > 2.0)) { P[i * 2] = -666; P[i * 2 + 1] = -666; continue; }
      const yp = ftol((fd / z) * S[i * 3 + 1]);
      const xp = ftol((S[i * 3] / z) * fd);
      P[i * 2] = xp + (W >> 1);
      P[i * 2 + 1] = (H >> 1) - yp;
    }
    for (let x = 0; x < this.defx; x++) {
      let px = P[x * 2], py = P[x * 2 + 1];
      for (let z = 1; z < this.defz; z++) {
        const k = (this.defx * z + x) * 2, nx = P[k], ny = P[k + 1];
        if ((nx !== -666 || ny !== -666) && (px !== -666 || py !== -666)) {
          drawLine(a, px, py, nx, ny, ca, W, H);
          drawLine(b, px, py, nx, ny, cb, W, H);
        }
        px = nx; py = ny;
      }
    }
  }
} // <--- Esta chave fecha a class Grid3d antes de function evolute

function evolute(src, dest, mask, incr) {
  let c = (src & mask) >>> 0;
  const d = (dest & mask) >>> 0;
  if (c !== mask && c < d) c += incr;
  if (c > d) c -= incr;
  return ((c & mask) | (src & ~mask)) >>> 0;
}

class Tentacles {
  constructor(rnd, crt) {
    this.rnd = rnd;
    this.enabled = 1;
    this.cycle = 0;
    this.grids = [];
    this.vals = new Float32Array(35);
    this.colors = new Uint32Array([0x184c2f, 0x482c6f, 0x583c0f]);
    this.col = 0x282c5f;
    this.dstcol = 0;
    this.lig = f32(1.15);
    this.ligs = f32(0.1);
    this.distt = 10.0;
    this.distt2 = 0;
    this.rot = 0;
    this.happens = 0;
    this.rotation = 0;
    this.lock = 0;

    let y = -17.0;
    for (let i = 0; i < 6; i++) {
      const sizez = crt.rand() % 30 + 45;
      const sizex = crt.rand() % 5 + 85;
      const defz = crt.rand() % 10 + 45;
      this.grids.push(new Grid3d(sizex, 15, sizez, defz, 0, y, f32(sizez)));
      y = f32(y + 8.0);
    }
  }

  prettyMove(cycle) {
    const R = this.rnd;
    if (this.happens) this.happens--;
    else if (this.lock === 0) {
      if (R.irand(200) !== 0) { this.happens = 0; this.lock = 0; }
      else { this.happens = R.irand(60) + 100; this.lock = ((this.happens * 3) / 2) | 0; }
    } else this.lock--;
    const target = this.happens ? 8.0 : 0.0;
    this.distt2 = f32((this.distt2 * 15.0 + target) * 0.0625);
    let t = 286.0 - (sinMul(cycle * 0.949999988079071, 1) + 1.0) * 90.0;
    if (this.happens) t = t * 0.6000000238418579;
    this.distt = f32((this.distt * 3.0 + t) * 0.25);
    let rt;
    if (this.happens === 0) {
      rt = sinMul(cycle, 0.09817477042468094) + 4.712388980384685;
    } else {
      this.rotation = R.irand(500) === 0 ? R.irand(2) : this.rotation;
      const r = cycle * (this.rotation ? 6.28318530717958 : -3.14159265358979);
      rt = r - Math.floor(r * 0.1591549430918955) * 6.28318530717958;
    }
    const a = Math.abs(ftol(rt - this.rot));
    const rp = this.rot + 6.28318530717958;
    if (a > Math.abs(ftol(rt - rp))) {
      const v = (rp * 15.0 + rt) * 0.0625;
      this.rot = v > 6.28318530717958 ? f32(v - 6.28318530717958) : f32(v);
      return;
    }
    const rm = this.rot - 6.28318530717958;
    if (a > Math.abs(ftol(rt - rm))) {
      const v = (rm * 15.0 + rt) * 0.0625;
      this.rot = v < 0 ? f32(v + 6.28318530717958) : f32(v);
      return;
    }
    this.rot = f32((this.rot * 15.0 + rt) * 0.0625);
  }

  apply(a, b, W, H, data, rapport, drawit) {
    const R = this.rnd;
    if (!drawit && this.ligs > 0) this.ligs = f32(-this.ligs);
    const lg = this.lig + this.ligs;
    this.lig = f32(lg);
    if (!(lg > 1.0099999904632568)) {
      if (!drawit) {
        this.lig = f32(1.0);
      } else {
        this.lig = f32(1.05);
        if (this.ligs < 0) this.ligs = f32(-this.ligs);
      }
      this.prettyMove(this.cycle);
      const c = this.cycle + 0.10000000149011612;
      this.cycle = f32(c);
      if (c > 1000.0) this.cycle = 0;
      return;
    }
    if (lg > 10.0 || lg < 1.100000023841858) this.ligs = f32(-this.ligs);
    if (this.lig < 6.300000190734863 && R.irand(30) === 0) this.dstcol = R.irand(3);
    const dest = this.colors[this.dstcol];
    this.col = evolute(this.col, dest, 0xff, 1);
    this.col = evolute(this.col, dest, 0xff00, 0x100);
    this.col = evolute(this.col, dest, 0xff0000, 0x10000);
    this.col = evolute(this.col, dest, 0xff000000, 0x1000000);
    const colA = lighten(this.col, f32((this.lig + 1.0) * 2));
    const colB = lighten(this.col, f32(this.lig * 0.3333333432674408 + 0.6700000166893005));
    let rap = f32(((rapport - 1.0) * 2 + 1.0) * 1.2000000476837158);
    if (((rapport - 1.0) * 2 + 1.0) * 1.2000000476837158 > 1.1200000047683716) rap = 1.1200000047683716;
    this.prettyMove(this.cycle);
    const dist = this.distt2, rotangle = this.rot, distt = this.distt;
    for (let g = 0; g < 6; g++) {
      for (let k = 0; k < 15; k++) {
        let v;
        if (data[R.irand(511)] < 0) v = -((-data[R.irand(511)]) >> 10);
        else v = data[R.irand(511)] >> 10;
        this.vals[k] = v * rap;
      }
      this.grids[g].update(rotangle, this.vals, dist);
    }
    this.cycle = f32(this.cycle + 0.009999999776482582);
    const d = ftol(distt);
    for (let g = 0; g < 6; g++) this.grids[g].draw(a, colB, b, colA, d, W, H);
  }
}

// ============================================================================
// PART 4/6: IFS FRACTAL SYSTEM (1:1 Fixed-Point 4096)
// ============================================================================

const NSIMI = 30;
const CX = 0, CY = 1, RR = 2, RR2 = 3, AA = 4, AA2 = 5;
const ICT = 0, IST = 1, ICT2 = 2, IST2 = 3, ICX = 4, ICY = 5, IR = 6, IR2 = 7;

class Fractal {
  constructor() {
    this.nbSimi = 0;
    this.f = new Float32Array(NSIMI * 6);
    this.i = new Int32Array(NSIMI * 8);
    this.depth = 0;
    this.col = 0;
    this.count = 0;
    this.speed = 6;
    this.width = 0;
    this.height = 0;
    this.lx = 0;
    this.ly = 0;
    this.rMean = 0;
    this.drMean = 0;
    this.dr2Mean = 0;
    this.curPt = 0;
    this.maxPt = 0;
    this.buffer1 = new Int32Array(0);
    this.buffer2 = new Int32Array(0);
  }
}

const SC_IFS = new Float64Array(4);
let TX_IFS = 0, TY_IFS = 0;

class Ifs {
  constructor(rnd, crt) {
    this.rnd = rnd;
    this.crt = crt;
    this.F = null;
    this.initialized = 0;
    this.buf = new Int32Array(0);
    this.bufPos = 0;
    this.curPt = 0;
    this.couleur = 0xc0c0c0c0;
    this.v = new Int32Array([2, 4, 3, 2]);
    this.colv = new Int32Array([2, 4, 3, 2]);
    this.mode = 2;
    this.justChanged = 0;
    this.cycle = 0;
  }

  reset() { this.F = null; this.initialized = 0; }

  gauss(c, A, S, half) {
    const y = (this.rnd.raw() & 0x7fffffff) * 5.91398858773573e-08;
    const e1 = exp87(-(y * y * S) * Math.LOG2E);
    const e2 = exp87(-S * Math.LOG2E);
    const r = ((1.0 - e1) * A) / (1.0 - e2);
    if (half) return r + c;
    return (this.rnd.raw() & 0x7fffffff) & 1 ? r + c : c - r;
  }

  randomSimis(F, at, n) {
    const f = F.f;
    for (let k = at; k < at + n; k++) {
      f[k * 6 + CX] = this.gauss(0, 0.800000011920929, 4.0, false);
      f[k * 6 + CY] = this.gauss(0, 0.800000011920929, 4.0, false);
      f[k * 6 + RR] = this.gauss(F.rMean, F.drMean, 3.0, false);
      f[k * 6 + RR2] = this.gauss(0, F.dr2Mean, 2.0, true);
      f[k * 6 + AA] = this.gauss(0, 360.0, 4.0, false) * 0.017453292519943278;
      f[k * 6 + AA2] = this.gauss(0, 360.0, 4.0, false) * 0.017453292519943278;
    }
  }

  init(w, h) {
    if (!this.F) this.F = new Fractal();
    const F = this.F;
    F.buffer1 = new Int32Array(0);
    F.buffer2 = new Int32Array(0);
    const i = this.rnd.raw() & 3;
    if (i === 1) { F.depth = 6; F.rMean = f32(0.6); F.drMean = f32(0.4); F.dr2Mean = f32(0.3); }
    else if (i === 2) { F.depth = 4; F.rMean = 0.5; F.drMean = f32(0.4); F.dr2Mean = f32(0.3); }
    else if (i === 3) { F.depth = 2; F.rMean = 0.5; F.drMean = f32(0.4); F.dr2Mean = f32(0.3); }
    else { F.depth = 10; F.rMean = f32(0.7); F.drMean = f32(0.3); F.dr2Mean = f32(0.4); }
    F.nbSimi = i + 2;
    F.maxPt = i + 1;
    if (F.depth + 2 >= 0) for (let k = F.depth + 3; k > 0; k--) F.maxPt *= F.nbSimi;
    F.buffer1 = new Int32Array(F.maxPt * 2);
    F.buffer2 = new Int32Array(F.maxPt * 2);
    F.speed = 6;
    F.width = w; F.height = h;
    F.lx = ((w - 1) / 2) | 0; F.ly = ((h - 1) / 2) | 0;
    F.curPt = 0; F.count = 0;
    F.col = this.crt.rand() % (h * w);
    this.randomSimis(F, 0, NSIMI);
  }

  transform(F, k, xo, yo) {
    const I = F.i, b = k * 8, Cx = I[b + ICX], Cy = I[b + ICY], R = I[b + IR], R2 = I[b + IR2];
    xo = Math.imul(xo - Cx, R) >> 12;
    yo = Math.imul(yo - Cy, R) >> 12;
    const xx = Math.imul(xo - Cx, R2) >> 12;
    const yy = -Math.imul(Cy + yo, R2) >> 12;
    TX_IFS = ((Math.imul(I[b + ICT], xo) - Math.imul(I[b + IST], yo) - Math.imul(I[b + IST2], yy) + Math.imul(I[b + ICT2], xx)) >> 12) + Cx;
    TY_IFS = ((Math.imul(I[b + ICT], yo) + Math.imul(I[b + IST], xo) + Math.imul(I[b + ICT2], yy) + Math.imul(I[b + IST2], xx)) >> 12) + Cy;
  }

  trace(F, xo, yo) {
    for (let k = 0; k < F.nbSimi; k++) {
      this.transform(F, k, xo, yo);
      const x = TX_IFS, y = TY_IFS;
      this.buf[this.bufPos] = (Math.imul(F.lx, x) >> 13) + F.lx;
      this.buf[this.bufPos + 1] = F.ly - (Math.imul(F.ly, y) >> 13);
      this.bufPos += 2;
      this.curPt++;
      if (F.depth && ((x - xo) & ~15) && ((y - yo) & ~15)) {
        F.depth--;
        this.trace(F, x, y);
        F.depth++;
      }
    }
  }

  drawFractal(F) {
    const f = F.f, I = F.i;
    for (let k = 0; k < F.nbSimi; k++) {
      const b = k * 8, a = k * 6;
      I[b + ICX] = ftol(f[a + CX] * 4096.0);
      I[b + ICY] = ftol(f[a + CY] * 4096.0);
      sincos87(f[a + AA], SC_IFS);
      I[b + ICT] = ftol(mulExt(4096.0, SC_IFS[2], SC_IFS[3]));
      I[b + IST] = ftol(mulExt(4096.0, SC_IFS[0], SC_IFS[1]));
      sincos87(f[a + AA2], SC_IFS);
      I[b + ICT2] = ftol(mulExt(4096.0, SC_IFS[2], SC_IFS[3]));
      I[b + IST2] = ftol(mulExt(4096.0, SC_IFS[0], SC_IFS[1]));
      I[b + IR] = ftol(f[a + RR] * 4096.0);
      I[b + IR2] = ftol(f[a + RR2] * 4096.0);
    }
    this.curPt = 0;
    this.buf = F.buffer2; this.bufPos = 0;
    for (let i = 0; i < F.nbSimi; i++) {
      const xo = I[i * 8 + ICX], yo = I[i * 8 + ICY];
      for (let j = 0; j < F.nbSimi; j++) {
        if (i === j) continue;
        this.transform(F, j, xo, yo);
        this.trace(F, TX_IFS, TY_IFS);
      }
    }
    F.curPt = this.curPt;
    const t = F.buffer1; F.buffer1 = F.buffer2; F.buffer2 = t;
  }

  drawIfs() {
    const F = this.F;
    const nb = F.nbSimi, f = F.f;
    const u = F.count * F.speed * 0.001;
    const uu = 1.0 - u;
    const u0 = f32(uu * uu * uu);
    const u1 = f32(u * (uu * uu) * 3.0);
    const u2 = f32(u * u * uu * 3.0);
    const u3 = f32(u * u * u);
    const S1 = nb, S2 = 2 * nb, S3 = 3 * nb, S4 = 4 * nb;
    for (let k = 0; k < nb; k++) {
      const c = k * 6, s1 = (S1 + k) * 6, s2 = (S2 + k) * 6, s3 = (S3 + k) * 6, s4 = (S4 + k) * 6;
      f[c] = u1 * f[s2] + u0 * f[s1] + u3 * f[s4] + u2 * f[s3];
      for (let q = 1; q < 6; q++) f[c + q] = u3 * f[s4 + q] + u2 * f[s3 + q] + u1 * f[s2 + q] + u0 * f[s1 + q];
    }
    this.drawFractal(F);
    if (F.count < ((1000 / F.speed) | 0)) F.count++;
    else {
      for (let k = 0; k < nb; k++) {
        const s1 = (S1 + k), s2 = (S2 + k) * 6, s3 = (S3 + k) * 6, s4 = (S4 + k);
        for (let q = 0; q < 6; q++) f[s2 + q] = f[s4 * 6 + q] * 2 - f[s3 + q];
        f.copyWithin(s1 * 6, s4 * 6, s4 * 6 + 6);
        F.i.copyWithin(s1 * 8, s4 * 8, s4 * 8 + 8);
      }
      this.randomSimis(F, S3, nb);
      this.randomSimis(F, S4, nb);
      F.count = 0;
    }
    F.col++;
    return F.buffer2;
  }

  apply(dst, src, w, h, increment) {
    if (!this.initialized) { this.initialized = 1; this.init(w, h); }
    this.cycle++;
    let shift;
    if (this.cycle >= 80) { this.cycle = 0; shift = 0; }
    else if (this.cycle < 40) shift = (this.cycle / 10) | 0;
    else shift = 7 - ((this.cycle / 10) | 0);
    const c = this.couleur;
    const color = ((c & 255) >>> shift) | ((((c >>> 8) & 255) >>> shift) << 8) | ((((c >>> 16) & 255) >>> shift) << 16)
      | (((c >>> 24) >>> shift) << 24);
    const pts = this.drawIfs();
    const nbpt = this.curPt;
    for (let i = 0; i < nbpt - 1; i += increment) {
      const x = pts[i * 2], y = pts[i * 2 + 1];
      if (x < w && y < h && x > 0 && y > 0) { const p = y * w + x; dst[p] = addSat(src[p], color); }
    }
    this.updateColour();
  }

  updateColour() {
    const R = this.rnd, v = this.v, col = this.colv;
    this.justChanged--;
    const c = this.couleur;
    col[3] = c >>> 24; col[2] = (c >>> 16) & 255; col[1] = (c >>> 8) & 255; col[0] = c & 255;
    let changed = false;
    if (this.mode === 0) {
      col[0] += v[0];
      if (col[0] > 255) { col[0] = 255; v[0] = -1 - (R.raw() & 3); }
      if (col[0] < 32) { col[0] = 32; v[0] = (R.raw() & 3) + 1; }
      col[1] += v[1];
      if (col[1] > 200) { col[1] = 200; v[1] = -2 - R.raw() % 3; }
      if (col[1] > col[0]) { col[1] = col[0]; v[1] = v[0]; }
      if (col[1] < 32) { col[1] = 32; v[1] = R.raw() % 3 + 2; }
      col[2] += v[2];
      if (col[2] > 64) { col[2] = 64; v[2] = -1 - (R.raw() & 3); }
      if (col[2] < 0) { col[2] = 0; v[2] = (R.raw() & 3) + 1; }
      col[3] += v[3];
      if (col[3] > 0) { col[3] = 0; v[3] = -1 - (R.raw() & 3); }
      if (col[3] < 0) { col[3] = 0; v[3] = (R.raw() & 3) + 1; }
      if (col[1] > 32 && col[2] < col[1] + 40 && col[1] < col[2] + 20 && col[0] < 64
        && R.raw() % 20 === 0 && this.justChanged < 0) {
        this.mode = R.raw() % 3 !== 0 ? 1 : 2;
        changed = true;
      }
    } else if (this.mode === 2) {
      col[0] += v[0];
      if (col[0] > 128) { col[0] = 128; v[0] = -1 - (R.raw() & 3); }
      if (col[0] < 16) { col[0] = 16; v[0] = (R.raw() & 3) + 1; }
      col[1] += v[1];
      if (col[1] > 200) { col[1] = 200; v[1] = -2 - R.raw() % 3; }
      if (col[1] > col[3]) { col[1] = col[3]; v[1] = v[3]; }
      if (col[1] < 32) { col[1] = 32; v[1] = R.raw() % 3 + 2; }
      col[2] += v[2];
      if (col[2] > 128) { col[2] = 128; v[2] = -1 - (R.raw() & 3); }
      if (col[2] < 0) { col[2] = 0; v[2] = (R.raw() & 3) + 1; }
      col[3] += v[3];
      if (col[3] > 255) { col[3] = 255; v[3] = -1 - (R.raw() & 3); }
      if (col[3] < 0) { col[3] = 0; v[3] = (R.raw() & 3) + 1; }
      if (col[1] > 32 && col[2] < col[1] + 40 && col[1] < col[2] + 20 && col[0] <= 63
        && R.raw() % 20 === 0 && this.justChanged < 0) {
        this.mode = R.raw() % 3 !== 0 ? 1 : 0;
        changed = true;
      }
    } else if (this.mode === 1) {
      col[0] += v[0];
      if (col[0] > 64) { col[0] = 64; v[0] = -1 - (R.raw() & 3); }
      if (col[0] < 0) { col[0] = 0; v[0] = (R.raw() & 3) + 1; }
      col[1] += v[1];
      if (col[1] > 200) { col[1] = 200; v[1] = -2 - R.raw() % 3; }
      if (col[1] > col[2] + 20) {
        col[1] = col[2] + 20;
        v[1] = -2 - R.raw() % 3;
        v[2] = (R.raw() & 3) + 1;
        v[0] = (R.raw() & 3) + 1;
      }
      if (col[1] < 0) { col[1] = 0; v[1] = R.raw() % 3 + 2; }
      col[2] += v[2];
      if (col[2] > 255) { col[2] = 255; v[2] = -1 - (R.raw() & 3); }
      if (col[2] > col[1] + 40) { col[2] = col[1] + 40; v[2] = -1 - (R.raw() & 3); }
      if (col[2] < 0) { col[2] = 0; v[2] = (R.raw() & 3) + 1; }
      col[3] += v[3];
      if (col[3] > 0) { col[3] = 0; v[3] = -1 - (R.raw() & 3); }
      if (col[3] < 0) { col[3] = 0; v[3] = (R.raw() & 3) + 1; }
      if (col[2] <= 63 && col[1] > 32 && col[0] > col[1] && col[0] > 32
        && R.raw() % 20 === 0 && this.justChanged < 0) {
        this.mode = (R.raw() & 1) ? 0 : 2;
        changed = true;
      }
    }
    if (changed) this.justChanged = 250;
    this.couleur = (((((col[3] << 8) | col[2]) << 8) | col[1]) << 8 | col[0]) >>> 0;
  }
}

// ============================================================================
// PART 5/6: ZOOM FILTER & MMX BILINEAR BLEND (1:1)
// ============================================================================

class ZoomFilterData {
  constructor() {
    this.vitesse = 127;
    this.pertedec = 8;
    this.sqrtperte = 16;
    this.middleX = 1;
    this.middleY = 1;
    this.reverse = 0;
    this.mode = 0;
    this.hPlaneEffect = 0;
    this.vPlaneEffect = 0;
    this.waveEffect = 0;
    this.hypercosEffect = 0;
    this.noisify = 0;
  }
}

const COEF_ZOOM = new Int32Array(256);
for (let h = 0; h < 16; h++) {
  for (let v = 0; v < 16; v++) {
    if (h === 0 && v === 0) { COEF_ZOOM[h * 16 + v] = 255; continue; }
    let i1 = (16 - h) * (16 - v), i2 = h * (16 - v), i3 = (16 - h) * v, i4 = h * v;
    if (i1) i1--;
    if (i2) i2--;
    if (i3) i3--;
    if (i4) i4--;
    COEF_ZOOM[h * 16 + v] = (i4 << 24) | (i3 << 16) | (i2 << 8) | i1;
  }
}

let VX_ZOOM = 0, VY_ZOOM = 0;

class ZoomFilter {
  constructor(rnd, crt) {
    this.rnd = rnd;
    this.crt = crt;
    this.enabled = 1;
    this.brutS = new Int32Array(0);
    this.brutD = new Int32Array(0);
    this.brutT = new Int32Array(0);
    this.prevX = 0; this.prevY = 0;
    this.generalSpeed = 0;
    this.reverse = 0;
    this.theMode = 4;
    this.waveEffect = 0;
    this.hypercosEffect = 0;
    this.vPlaneEffect = 0;
    this.hPlaneEffect = 0;
    this.noisify = 2;
    this.middleX = 0; this.middleY = 0;
    this.mustInitBuffers = 1;
    this.interlaceStart = -2;
    this.buffratio = 0;
    this.firedec = new Int32Array(0);
  }

  apply(pix1, pix2, zf, w, h, switchIncr, switchMult) {
    if (!this.enabled) return;
    if (this.prevX !== w || this.prevY !== h) {
      this.prevX = w; this.prevY = h;
      this.middleX = w >>> 1; this.middleY = h >>> 1;
      this.mustInitBuffers = 1;
    }
    if (this.interlaceStart === -2 && zf) {
      this.reverse = (zf.reverse << 24) >> 24;
      const gs = f32((zf.vitesse - 128) * 0.0078125);
      this.generalSpeed = this.reverse ? f32(-gs) : gs;
      this.middleX = zf.middleX; this.middleY = zf.middleY;
      this.theMode = zf.mode;
      this.hPlaneEffect = zf.hPlaneEffect; this.vPlaneEffect = zf.vPlaneEffect;
      this.waveEffect = zf.waveEffect; this.hypercosEffect = zf.hypercosEffect;
      this.noisify = zf.noisify;
      this.interlaceStart = 0;
    }
    if (this.mustInitBuffers) {
      const n = this.prevX * this.prevY;
      this.mustInitBuffers = 0;
      this.brutS = new Int32Array(n * 2);
      this.brutD = new Int32Array(n * 2);
      this.brutT = new Int32Array(n * 2);
      this.buffratio = 0;
      this.firedec = new Int32Array(this.prevY);
      this.generateWaterFX();
      this.interlaceStart = 0;
      this.makeZoomBufferStripe(this.prevY);
      this.brutS.set(this.brutT);
      this.brutD.set(this.brutT);
    }
    if (this.interlaceStart === -1) {
      const S = this.brutS, D = this.brutD, r = this.buffratio, n = this.prevY * this.prevX * 2;
      for (let i = 0; i < n; i++) S[i] = (Math.imul(D[i] - S[i], r) >> 16) + S[i];
      this.buffratio = 0;
      const t = this.brutT; this.brutT = this.brutD; this.brutD = t;
      this.interlaceStart = -2;
    }
    if (this.interlaceStart >= 0) this.makeZoomBufferStripe(this.prevY >> 4);
    if (switchIncr !== 0) {
      this.buffratio += switchIncr;
      if (this.buffratio > 0xffff) this.buffratio = 0xffff;
    }
    if (switchMult !== 1.0) this.buffratio = ftol((1.0 - switchMult) * 65535.0 + this.buffratio * switchMult);
    zoomMMX(this.prevX, this.prevY, pix1, pix2, this.brutS, this.brutD, this.buffratio);
  }

  generateWaterFX() {
    const R = this.rnd;
    let decc = R.irand(8) - 4, spdc = R.irand(8) - 4, accel = R.irand(8) - 4;
    for (let loopv = this.prevY; loopv !== 0;) {
      loopv--;
      this.firedec[loopv] = decc;
      decc += (spdc / 10) | 0;
      spdc += R.irand(3) - R.irand(3);
      if (decc > 4) spdc -= 1;
      if (decc < -4) spdc += 1;
      if (spdc > 30) spdc = spdc - R.irand(3) + ((accel / 10) | 0);
      if (spdc < -30) spdc = spdc + R.irand(3) + ((accel / 10) | 0);
      if (decc > 8 && spdc > 1) spdc -= R.irand(3) - 2;
      if (decc < -8 && spdc < -1) spdc += R.irand(3) + 2;
      if (decc > 8 || decc < -8) decc = ((decc * 8) / 9) | 0;
      accel += R.irand(2) - R.irand(2);
      if (accel > 20) accel -= 2;
      if (accel < -20) accel += 2;
    }
  }

  makeZoomBufferStripe(incr) {
    const prevX = this.prevX, prevY = this.prevY, T = this.brutT;
    const ratio = f32(2.0 / prevX);
    const invRatio = f32(16.0 / ratio);
    const minVal = f32(ratio * 0.0625);
    let Y = f32((this.interlaceStart - this.middleY) * ratio);
    let maxEnd = prevY;
    if (maxEnd > incr + this.interlaceStart) maxEnd = incr + this.interlaceStart;
    let y = this.interlaceStart;
    for (; y < prevY && y < maxEnd; y++) {
      let premul = y * prevX * 2;
      let X = f32(-(this.middleX * ratio));
      for (let x = 0; x < prevX; x++) {
        this.zoomVector(X, Y);
        let vx = VX_ZOOM, vy = VY_ZOOM;
        if (!(minVal < Math.abs(vx) || minVal === Math.abs(vx))) vx = vx < 0 ? -minVal : minVal;
        if (!(minVal < Math.abs(vy) || minVal === Math.abs(vy))) vy = vy < 0 ? -minVal : minVal;
        T[premul] = ftol((X - vx) * invRatio) + (this.middleX << 4);
        T[premul + 1] = ftol((Y - vy) * invRatio) + (this.middleY << 4);
        premul += 2;
        X = f32(X + ratio);
      }
      Y = f32(Y + ratio);
    }
    this.interlaceStart += incr;
    if (y >= prevY - 1) this.interlaceStart = -1;
  }

  zoomVector(X, Y) {
    const sq = f32(X * X + Y * Y);
    let coef = (this.generalSpeed + 1.0) * 0.019999999552965164;
    switch (this.theMode) {
      case 1: coef = sinMul(sq * 20.0, 0.01) + coef; break;
      case 2: coef = coef - (sq - 0.30000001192092896) * 0.06666667014360428; break;
      case 3: coef = sq * 0.10000000149011612 + coef; break;
      case 4: coef = sq * 3.5 + coef; break;
      case 9: coef = coef * Y * 4.0; break;
      default: break;
    }
    if (coef < -2.009999990463257) coef = -2.009999990463257;
    else if (coef > 2.009999990463257) coef = 2.009999990463257;
    let vx = f32(X * coef), vy;
    if (this.noisify) {
      vx = f32((this.crt.rand() * 3.0518509447574615e-05 - 0.5) * 0.019999999552965164 + vx);
      const vyf = f32(coef * Y);
      vy = (this.crt.rand() * 3.0518509447574615e-05 - 0.5) * 0.019999999552965164 + vyf;
    } else {
      vy = coef * Y;
    }
    if (this.hypercosEffect) {
      vx = sinMul(Y * 10.0, 0.008333333333333333) + vx;
      vy = sinMul(X * 10.0, 0.008333333333333333) + vy;
    }
    if (this.hPlaneEffect) vx = this.hPlaneEffect * Y * 0.0024999999441206455 + vx;
    if (this.vPlaneEffect) vy = this.vPlaneEffect * X * 0.0024999999441206455 + vy;
    VX_ZOOM = vx; VY_ZOOM = vy;
  }
}

function zoomMMX(prevX, prevY, src, dst, S, D, ratio) {
  const ax = (prevX - 1) << 4, ay = (prevY - 1) << 4, n = prevX * prevY;
  for (let i = 0, j = 0; i < n; i++, j += 2) {
    const s0 = S[j], s1 = S[j + 1];
    const px = (Math.imul(D[j] - s0, ratio) >> 16) + s0;
    const py = (Math.imul(D[j + 1] - s1, ratio) >> 16) + s1;
    let pos = 0, c = 0;
    if ((py >>> 0) < ay && (px >>> 0) < ax) {
      pos = (px >> 4) + Math.imul(py >> 4, prevX);
      c = COEF_ZOOM[((px & 15) << 4) + (py & 15)];
    }
    const c0 = c & 255, c1 = (c >>> 8) & 255, c2 = (c >>> 16) & 255, c3 = c >>> 24;
    const a = src[pos], b = src[pos + 1], e = src[pos + prevX], f = src[pos + prevX + 1];
    let lo = (Math.imul(a & 0xff00ff, c0) + Math.imul(b & 0xff00ff, c1)) | 0;
    lo = (lo + Math.imul(e & 0xff00ff, c2) + Math.imul(f & 0xff00ff, c3)) | 0;
    let hi = (Math.imul((a >>> 8) & 0xff00ff, c0) + Math.imul((b >>> 8) & 0xff00ff, c1)) | 0;
    hi = (hi + Math.imul((e >>> 8) & 0xff00ff, c2) + Math.imul((f >>> 8) & 0xff00ff, c3)) | 0;
    dst[i] = ((lo >>> 8) & 0xff00ff) | (hi & 0xff00ff00);
  }
}
// ============================================================================
// PART 6A/6: GOOM CORE 1:1 (RYAN CIRCELLI RE — FULL RESOLUTION)
// ============================================================================

const STATES_CORE = [
  { drawIFS: 1, drawPoints: 0, drawTentacle: 1, drawScope: 0, farVal: 4, rangemin: 0, rangemax: 100 },
  { drawIFS: 1, drawPoints: 0, drawTentacle: 0, drawScope: 0, farVal: 1, rangemin: 101, rangemax: 140 },
  { drawIFS: 1, drawPoints: 0, drawTentacle: 1, drawScope: 0, farVal: 2, rangemin: 141, rangemax: 200 },
  { drawIFS: 0, drawPoints: 1, drawTentacle: 1, drawScope: 0, farVal: 2, rangemin: 201, rangemax: 260 },
  { drawIFS: 0, drawPoints: 1, drawTentacle: 1, drawScope: 0, farVal: 0, rangemin: 261, rangemax: 330 },
  { drawIFS: 0, drawPoints: 1, drawTentacle: 1, drawScope: 1, farVal: 4, rangemin: 331, rangemax: 400 },
  { drawIFS: 0, drawPoints: 0, drawTentacle: 0, drawScope: 1, farVal: 5, rangemin: 401, rangemax: 450 },
  { drawIFS: 0, drawPoints: 0, drawTentacle: 1, drawScope: 1, farVal: 1, rangemin: 451, rangemax: 510 }
];

const NORMAL = 0, WAVE = 1, CRYSTAL_BALL = 2, SCRUNCH = 3, AMULETTE = 4, WATER = 5, HYPERCOS1 = 6, HYPERCOS2 = 7, YONLY = 8, SPEEDWAY = 9;

class GoomCore {
  constructor(w, h, seed) {
    this.w = 0; this.h = 0;
    this.crt = new Crt();
    this.rnd = new GoomRandom();
    this.sound = new SoundInfo();
    this.p1 = new Uint32Array(0);
    this.p2 = new Uint32Array(0);
    this.out = new Uint32Array(0);
    this.cycle = 0;
    this.curState = STATES_CORE[6];
    this.lockvar = 0;
    this.goomvar = 0;
    this.loopvar = 0;
    this.stopLines = 0;
    this.ifsIncr = 1;
    this.decayIfs = 0;
    this.recayIfs = 0;
    this.cyclesSinceLastChange = 0;
    this.drawLinesDuration = 80;
    this.lineMode = 80;
    this.switchMultAmount = f32(29.0 / 30.0);
    this.switchIncrAmount = 0x7f;
    this.switchMult = 1.0;
    this.switchIncr = 0x7f;
    this.stateSelectionRnd = 0;
    this.stateSelectionBlocker = 0;
    this.previousZoomSpeed = 128;
    this.zfd = new ZoomFilterData();

    this.stars = new Stars(this.rnd);
    this.zoom = new ZoomFilter(this.rnd, this.crt);
    this.tentacles = new Tentacles(this.rnd, this.crt);
    this.convolve = new Convolve();

    this.w = w; this.h = h;
    this.allocBuffers();
    this.rnd.init(this.crt, seed);
    this.ifs = new Ifs(this.rnd, this.crt);
    const fh = f32(h);
    this.line1 = new GMLine(this.rnd, w, h, GML_HLINE, fh, 6, GML_CIRCLE, f32(fh * 0.4000000059604645), 4);
    this.line2 = new GMLine(this.rnd, w, h, GML_HLINE, 0, 6, GML_CIRCLE, f32(h * 0.20000000298023224), 1);
  }

  allocBuffers() {
    const n = this.w * this.h;
    this.p1 = new Uint32Array(n);
    this.p2 = new Uint32Array(n);
    this.out = new Uint32Array(n);
  }

  setResolution(w, h) {
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h;
    this.allocBuffers();
    this.ifs.reset();
    this.line1.setRes(w, h);
    this.line2.setRes(w, h);
  }

  pointFilter(pix, r, g, b, t1, t2, t3, t4, cycle) {
    const w = this.w, h = this.h;
    const x = ftol(cosMul(cycle / t3, t1)) + ((w / 2) | 0);
    const y = ftol(sinMul(cycle / t4, t2)) + ((h / 2) | 0);
    if ((x >>> 0) > 1 && (y >>> 0) > 1 && (x >>> 0) < ((w - 2) >>> 0) && (y >>> 0) < ((h - 2) >>> 0)) {
      const c = b | (g << 8) | (r << 16);
      pix[(x + 1) + w * y] = c;
      pix[x + w * (y + 1)] = c;
      pix[(x + 1) + w * (y + 1)] = 0xffffff;
      pix[(x + 2) + w * (y + 1)] = c;
      pix[(x + 1) + w * (y + 2)] = c;
    }
  }

  chooseLine(far) {
    const R = this.rnd, w = this.w, h = this.h;
    const mode = R.irand(3);
    let amplitude = 1.0, param1 = 0, param2 = 0;
    if (mode === 0) {
      if (far) { param1 = param2 = f32(0.47); amplitude = f32(0.8); }
      else if (R.irand(3) === 0) { param1 = param2 = 0; amplitude = 3.0; }
      else if (R.irand(2)) { param1 = f32(h * 0.4000000059604645); param2 = f32(h * 0.2199999988079071); }
      else { param1 = param2 = f32(h * 0.35); }
    } else if (mode === 1) {
      if (R.irand(4) === 0 && !far) { param1 = param2 = f32(h * 0.5); amplitude = 2.0; }
      else { param1 = (h / 7) | 0; param2 = f32(h * 0.8571428656578064); }
    } else {
      if (R.irand(3) === 0 && !far) { param1 = param2 = f32(w * 0.5); amplitude = 1.5; }
      else { param1 = f32(w * 0.1428571492433548); param2 = f32(w * 0.8571428656578064); }
    }
    return { param1, param2, couleur: R.irand(6), mode, amplitude };
  }

  switchLines() {
    const c = this.chooseLine(this.stopLines);
    let couleur = c.couleur, couleur2 = 5 - couleur;
    if (this.stopLines) {
      this.stopLines--;
      if (this.rnd.irand(2)) { couleur = 6; couleur2 = 6; }
    }
    this.line1.switchTo(c.mode, c.param1, c.amplitude, couleur);
    this.line2.switchTo(c.mode, c.param2, c.amplitude, couleur2);
  }

  update(data, forceMode = 0) {
    const R = this.rnd, w = this.w, h = this.h, snd = this.sound, zfd = this.zfd;
    const pointWidth = ((w * 2) / 5) | 0, pointHeight = ((h * 2) / 5) | 0;
    snd.evaluate(data);
    const lfd = snd.volume * 0.6666666865348816 + snd.speedvar * 0.006666666828095913;
    const largfactor = lfd > 1.5 ? 1.5 : f32(lfd);

    this.decayIfs--;
    if (this.decayIfs > 0) this.ifsIncr += 2;
    if (this.decayIfs === 0) this.ifsIncr = 0;
    if (this.recayIfs) {
      this.ifsIncr -= 2;
      this.recayIfs--;
      if (this.recayIfs === 0 && this.ifsIncr <= 0) this.ifsIncr = 1;
    }
    if (this.ifsIncr > 0) this.ifs.apply(this.p1, this.p2, w, h, this.ifsIncr);

    if (this.curState.drawPoints && !(snd.speedvar * 80.0 + 15.0 < 15.0)) {
      const lf = largfactor;
      const PH = pointHeight >>> 0, PW = pointWidth >>> 0;
      const tA = f32((PH - 6.0) * lf + 5.0), tB = f32((PW - 6.0) * lf + 5.0);
      const tC = f32((PH >>> 1) * lf), tD = f32((PW >>> 1) * lf);
      const ph3 = Math.floor(PH / 3);
      const tE = f32((ph3 + 5.0) * lf), tF = f32(ph3 * lf + 20.0), tG = f32(PH * lf);
      let i = 1, j = 15;
      do {
        this.loopvar = ftol(snd.speedvar * 50.0 + this.loopvar + 1.0);
        const fi = i;
        this.pointFilter(this.p1, 0xff, 0xff, 0x33, tB, tA, f32(fi * 152.0), 128.0, (this.loopvar + 2032 * i) >>> 0);
        const q = (this.loopvar / i) | 0;
        const fi10 = f32(fi * 10.0);
        this.pointFilter(this.p1, 0xff, 0xcc, 0x05, f32(tD / fi + fi10), f32(tC / fi + fi10), 96.0, f32(fi * 80.0), q >>> 0);
        const u = f32(tE / fi + fi10);
        this.pointFilter(this.p1, 0x55, 0x05, 0xff, u, u, f32(fi + 122.0), 134.0, q >>> 0);
        this.pointFilter(this.p1, 0, 0, 0, tF, tF, 58.0, f32(fi * 66.0), q >>> 0);
        const v = f32((tG + fi10) / fi);
        this.pointFilter(this.p1, 0xff, 0xff, 0xff, v, v, 66.0, 74.0, (this.loopvar + 500 * i) >>> 0);
        j += 15; i++;
      } while (!(snd.speedvar * 80.0 + 15.0 < j));
    }

    this.lockvar--;
    if (this.lockvar < 0) this.lockvar = 0;

    if ((snd.timeSinceLastGoom === 0 || forceMode > 0 || this.cyclesSinceLastChange > 300) && R.irand(16) === 0) {
      const v = R.irand(32);
      const resetWH = () => { zfd.waveEffect = 0; zfd.hypercosEffect = 0; };
      const waveBlock = () => {
        zfd.mode = WAVE; zfd.reverse = 0;
        zfd.waveEffect = R.irand(3) === 0 ? 1 : 0;
        if (R.irand(2)) zfd.vitesse = (zfd.vitesse + 127) >> 1;
      };
      if (v === 0 || v === 10) { zfd.hypercosEffect = R.irand(2); waveBlock(); }
      else if (v === 13 || v === 20 || v === 21) waveBlock();
      else if (v === 1 || v === 11) { zfd.mode = CRYSTAL_BALL; resetWH(); }
      else if (v === 2 || v === 12) { zfd.mode = AMULETTE; resetWH(); }
      else if (v === 3) { zfd.mode = WATER; resetWH(); }
      else if (v === 4 || v === 14) { zfd.mode = SCRUNCH; resetWH(); }
      else if (v === 5 || v === 15 || v === 22) {
        zfd.mode = HYPERCOS1; zfd.waveEffect = 0;
        zfd.hypercosEffect = R.irand(3) === 0 ? 1 : 0;
      }
      else if (v === 6 || v === 16) { zfd.mode = HYPERCOS2; resetWH(); }
      else if (v === 7 || v === 17) {
        zfd.mode = CRYSTAL_BALL;
        zfd.waveEffect = R.irand(4) === 0 ? 1 : 0;
        zfd.hypercosEffect = R.irand(2);
      }
      else if (v === 8 || v === 18 || v === 19) { zfd.mode = SCRUNCH; zfd.waveEffect = 1; zfd.hypercosEffect = 1; }
      else if (v === 29 || v === 30) zfd.mode = YONLY;
      else if (v === 31 || v === 32) zfd.mode = SPEEDWAY;
      else { zfd.mode = NORMAL; resetWH(); }
    }

    let pzfd = null;
    if (this.lockvar === 0) {
      if (snd.timeSinceLastGoom === 0) {
        this.goomvar++;
        if (this.stateSelectionBlocker === 0) {
          if (R.irand(3) !== 0) { this.stateSelectionRnd = R.irand(510); this.stateSelectionBlocker = 3; }
        } else this.stateSelectionBlocker--;
        for (const s of STATES_CORE) {
          if (s.rangemin <= this.stateSelectionRnd && this.stateSelectionRnd <= s.rangemax) this.curState = s;
        }
        if (this.curState.drawIFS && this.ifsIncr <= 0) { this.recayIfs = 5; this.ifsIncr = 11; }
        if (!this.curState.drawIFS && this.ifsIncr > 0 && this.decayIfs <= 0) this.decayIfs = 100;
        if (!this.curState.drawScope) { this.stopLines = 0; this.lineMode = this.drawLinesDuration; }
        this.lockvar = 50;
        const newvit = ftol(129.0 - log10_87(snd.speedvar * 60.0 + 1.0) * 3.5);
        if (zfd.reverse && this.cycle % 13 === 0 && this.crt.rand() % 5 === 0) {
          zfd.reverse = 0; zfd.vitesse = 126; this.lockvar = 75;
        }
        if (R.irand(10) === 0) { zfd.reverse = 1; this.lockvar = 100; }
        if (R.irand(10) === 0) zfd.vitesse = 127;
        if (R.irand(12) === 0) zfd.vitesse = 129;
        const m = R.irand(25);
        if (m === 0 || m === 3 || m === 6) { zfd.middleY = h - 1; zfd.middleX = (w / 2) | 0; }
        else if (m === 1 || m === 4) zfd.middleX = w - 1;
        else if (m === 2 || m === 5) zfd.middleX = 1;
        else { zfd.middleY = (h / 2) | 0; zfd.middleX = (w / 2) | 0; }
        if (zfd.mode === WATER || zfd.mode === YONLY || zfd.mode === AMULETTE) {
          zfd.middleX = (w / 2) | 0; zfd.middleY = (h / 2) | 0;
        }
        const p = R.irand(15);
        if (p === 0) {
          zfd.vPlaneEffect = R.irand(3) - R.irand(3);
          zfd.hPlaneEffect = R.irand(3) - R.irand(3);
        } else if (p === 3) {
          zfd.vPlaneEffect = 0;
          zfd.hPlaneEffect = R.irand(8) - R.irand(8);
        } else if (p >= 4 && p <= 7) {
          zfd.vPlaneEffect = R.irand(5) - R.irand(5);
          zfd.hPlaneEffect = -zfd.vPlaneEffect;
        } else if (p === 8) {
          zfd.hPlaneEffect = R.irand(8) + 5;
          zfd.vPlaneEffect = -zfd.hPlaneEffect;
        } else if (p === 9) {
          zfd.vPlaneEffect = R.irand(8) + 5;
          zfd.hPlaneEffect = -zfd.hPlaneEffect;
        } else if (p === 13) {
          zfd.hPlaneEffect = 0;
          zfd.vPlaneEffect = R.irand(10) - R.irand(10);
        } else if (p === 14) {
          zfd.hPlaneEffect = R.irand(10) - R.irand(10);
          zfd.vPlaneEffect = R.irand(10) - R.irand(10);
        } else if (p < 10) {
          zfd.hPlaneEffect = 0; zfd.vPlaneEffect = 0;
        }
        if (R.irand(5) !== 0) zfd.noisify = 0;
        else { zfd.noisify = R.irand(2) + 1; this.lockvar *= 2; }
        if (zfd.mode === AMULETTE) { zfd.vPlaneEffect = 0; zfd.hPlaneEffect = 0; zfd.noisify = 0; }
        if (zfd.middleX === 1 || zfd.middleX === w - 1) {
          zfd.vPlaneEffect = 0;
          if (R.irand(2)) zfd.hPlaneEffect = 0;
        }
        if (newvit < zfd.vitesse) {
          pzfd = zfd;
          if (((newvit >>> 0) < 0x79 && zfd.vitesse < 0x7a && this.cycle % 3 === 0) || R.irand(40) === 0) {
            zfd.vitesse = 0x80 - R.irand(2) + R.irand(2);
            zfd.reverse = zfd.reverse ? 0 : 1;
          } else {
            zfd.vitesse = ((zfd.vitesse * 7 + newvit) >>> 0) >>> 3;
          }
          this.lockvar += 50;
        }
        if (this.lockvar > 150) { this.switchIncr = this.switchIncrAmount; this.switchMult = 1.0; }
      }
      if (R.irand(700) === 0) {
        zfd.pertedec = 8; zfd.sqrtperte = 16; zfd.vitesse = 127;
        this.goomvar = 1;
        this.lockvar += 50;
        this.switchIncr = this.switchIncrAmount;
        this.switchMult = 1.0;
        pzfd = zfd;
      }
    }
    if (snd.speedvar < 0.009999999776482582 && zfd.vitesse < 124 && (this.cycle & 0xf) === 0) {
      zfd.vitesse += 3; zfd.pertedec = 8; zfd.sqrtperte = 16; this.goomvar = 0; pzfd = zfd;
    }
    if (this.cycle % 73 === 0 && zfd.vitesse < 123) { zfd.vitesse++; pzfd = zfd; }
    if (this.cycle % 101 === 0 && zfd.pertedec === 7) { pzfd = zfd; zfd.pertedec = 8; zfd.sqrtperte = 16; }
    if (forceMode > 0 && forceMode <= 10) { pzfd = zfd; zfd.mode = forceMode - 1; }
    if (forceMode === -1) pzfd = null;
    if (pzfd) {
      this.cyclesSinceLastChange = 0;
      let diff = zfd.vitesse - this.previousZoomSpeed;
      this.switchIncr = this.switchIncrAmount;
      if (diff < 0) diff = -diff;
      if (diff > 2) this.switchIncr = (((diff + 2) / 2) | 0) * this.switchIncrAmount;
      this.previousZoomSpeed = zfd.vitesse;
      this.switchMult = 1.0;
      if ((snd.timeSinceLastGoom === 0 && snd.totalgoom < 2) || forceMode > 0) {
        this.switchIncr = 0;
        this.switchMult = this.switchMultAmount;
      }
    } else if (this.cyclesSinceLastChange > 300) {
      pzfd = zfd;
      this.cyclesSinceLastChange = 0;
    } else this.cyclesSinceLastChange++;

    this.zoom.apply(this.p1, this.p2, pzfd, w, h, this.switchIncr, this.switchMult);
    this.tentacles.apply(this.p2, this.p1, w, h, snd.samples, snd.accelvar, this.curState.drawTentacle);
    this.stars.apply(this.p1, snd, w, h);

    if ((this.stopLines & 0xf000) || !this.curState.drawScope) {
      const c = this.chooseLine(1);
      this.line1.switchTo(c.mode, c.param1, c.amplitude, 6);
      this.line2.switchTo(c.mode, c.param2, c.amplitude, 6);
      this.stopLines &= 0xfff;
    }
    if (this.lineMode !== this.drawLinesDuration) {
      this.lineMode--;
      if (this.lineMode === -1) this.lineMode = 0;
    } else if (this.cycle % 80 === 0 && R.irand(5) === 0 && this.lineMode) this.lineMode--;
    if (this.cycle % 120 === 0 && R.irand(4) === 0 && this.curState.drawScope) {
      if (this.lineMode === 0) this.lineMode = this.drawLinesDuration;
      else if (this.lineMode === this.drawLinesDuration) {
        this.lineMode--;
        this.switchLines();
      }
    }
    if (this.lineMode !== 0 || snd.timeSinceLastGoom < 5) {
      this.line2.power = this.line1.power;
      this.line1.draw(data, 0, this.p2);
      this.line2.draw(data, 512, this.p2);
      if (this.cycle % 121 === 9 && R.irand(3) === 1 && (this.lineMode === 0 || this.lineMode === this.drawLinesDuration)) {
        this.switchLines();
      }
    }

    const src = this.p1;
    this.p1 = this.p2; this.p2 = src;
    this.cycle = (this.cycle + 1) >>> 0;
    this.convolve.apply(src, this.out, w * h, snd);
    return this.out;
  }
}
// ============================================================================
// GOOM BITMAP TEXT — EXACT PORT OF gfontlib.c (WITH AUTO-FALLBACK)
// ============================================================================

class GoomText {
  constructor() {
    this.width = 1277;
    this.height = 21;
    this.surface = null;
    this.pos = new Int32Array(256);
    this.wid = new Int32Array(256);
    this.displayTimer = 0;
    this.currentTitle = '';
  }

  load() {
    if (this.surface !== null) return;
    const ip = window.THE_FONT_RLE;
    if (!ip || ip.length === 0) return;

    // 1. Byte-level zero-RLE decompressor (exact match for gfontrle.h)
    const totalBytes = this.width * this.height * 4;
    const gfont = new Uint8Array(totalBytes + 512);
    let i = 0, j = 0;
    while (i < ip.length && j < totalBytes) {
      const c = ip[i++];
      if (c === 0 && i < ip.length) {
        let nb = ip[i++];
        while (nb-- > 0 && j < totalBytes) {
          gfont[j++] = 0;
        }
      } else {
        gfont[j++] = c;
      }
    }

    // 2. Convert RGBA -> 0xAARRGGBB
    const totalPixels = this.width * this.height;
    this.surface = new Uint32Array(totalPixels);
    for (let p = 0; p < totalPixels; p++) {
      const o = p * 4;
      const r = gfont[o];
      const g = gfont[o + 1];
      const b = gfont[o + 2];
      const a = gfont[o + 3];
      this.surface[p] = ((a << 24) | (r << 16) | (g << 8) | b) >>> 0;
    }

    // 3. Scan columns ignoring the purple separator (121, 17, 164)
    let c = 32, inChar = 0, startX = 0;
    for (let x = 0; x < this.width && c < 127; x++) {
      let hasGlyph = 0;
      for (let y = 0; y < this.height; y++) {
        const px = this.surface[y * this.width + x];
        const a = px >>> 24;
        const r = (px >>> 16) & 255;
        const g = (px >>> 8) & 255;
        const b = px & 255;
        if (a > 16 && !(r === 121 && g === 17 && b === 164)) {
          hasGlyph = 1;
          break;
        }
      }
      if (hasGlyph && !inChar) {
        inChar = 1;
        startX = x;
      } else if (!hasGlyph && inChar) {
        inChar = 0;
        this.pos[c] = startX;
        this.wid[c] = x - startX;
        c++;
      }
    }
    if (inChar && c < 127) {
      this.pos[c] = startX;
      this.wid[c] = this.width - startX;
    }

    // Map lowercase to uppercase if strip only has uppercase
    for (let ch = 97; ch <= 122; ch++) {
      if (this.wid[ch] <= 0 && this.wid[ch - 32] > 0) {
        this.pos[ch] = this.pos[ch - 32];
        this.wid[ch] = this.wid[ch - 32];
      }
    }

    this.pos[32] = 0;
    this.wid[32] = 8;
  }

  triggerTrack(artist, title) {
    const label = artist ? `${artist} - ${title}` : (title || '');
    if (!label || label === this.currentTitle) return;
    this.currentTitle = label;
    this.displayTimer = 180;
  }

  drawText(buf, resolx, resoly, x, y, str, chspace = 1, center = 1) {
    if (!this.surface) this.load();
    if (!this.surface || !buf || !str) return;

    const sp = chspace | 0;
    let totalW = -sp;
    for (let i = 0; i < str.length; i++) {
      const ch = str.charCodeAt(i) & 255;
      totalW += (ch === 32 ? 8 : (this.wid[ch] > 0 ? this.wid[ch] : 6)) + sp;
    }

    let curX = center ? (x - ((totalW / 2) | 0)) : x;
    const drawY = y - ((this.height / 2) | 0);

    for (let i = 0; i < str.length; i++) {
      const ch = str.charCodeAt(i) & 255;
      if (ch === 32) {
        curX += 8 + sp;
        continue;
      }
      const gw = this.wid[ch];
      const gx = this.pos[ch];
      if (gw <= 0) {
        curX += 6 + sp;
        continue;
      }

      for (let fy = 0; fy < this.height; fy++) {
        const dy = drawY + fy;
        if (dy < 0 || dy >= resoly) continue;
        for (let fx = 0; fx < gw; fx++) {
          const dx = curX + fx;
          if (dx < 0 || dx >= resolx) continue;

          const src = this.surface[fy * this.width + (gx + fx)];
          const sr = (src >>> 16) & 255;
          const sg = (src >>> 8) & 255;
          const sb = src & 255;
          if (sr === 121 && sg === 17 && sb === 164) continue;

          const a = src >>> 24;
          if (a > 0) {
            const idx = dy * resolx + dx;
            const dst = buf[idx];
            const a2 = 255 - a;
            const nr = (sr * a + ((dst >>> 16) & 255) * a2) >> 8;
            const ng = (sg * a + ((dst >>> 8) & 255) * a2) >> 8;
            const nb = (sb * a + (dst & 255) * a2) >> 8;
            buf[idx] = ((nr << 16) | (ng << 8) | nb) >>> 0;
          }
        }
      }
      curX += gw + sp;
    }
  }
}

// ============================================================================
// MEDIAMONKEY 2024 NATIVE VISUALIZER (extends BaseVis)
// ============================================================================

const BLIT_VS_1TO1 = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const BLIT_FS_1TO1 = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_frame;
void main() {
  vec4 bgra = texture(u_frame, v_uv);
  fragColor = vec4(bgra.b, bgra.g, bgra.r, 1.0);
}`;


window.GoomCore = GoomCore;
window.GoomText = GoomText;
window.STATES_CORE = STATES_CORE;
window.BLIT_VS_1TO1 = BLIT_VS_1TO1;
window.BLIT_FS_1TO1 = BLIT_FS_1TO1;

(function initStandaloneGoom() {
  const canvas = document.getElementById('glcanvas');
  if (!canvas || typeof BaseVis !== 'undefined') return;

  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
  if (!gl) return;

  const buildShader = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  };

  const prog = gl.createProgram();
  gl.attachShader(prog, buildShader(gl.VERTEX_SHADER, BLIT_VS_1TO1));
  gl.attachShader(prog, buildShader(gl.FRAGMENT_SHADER, BLIT_FS_1TO1));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const quadVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const posLoc = gl.getAttribLocation(prog, 'a_pos');
  gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

  const frameTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, frameTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  let renderW = Math.max(320, window.innerWidth || 800);
  let renderH = Math.max(240, window.innerHeight || 600);
  canvas.width = renderW;
  canvas.height = renderH;
  gl.viewport(0, 0, renderW, renderH);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, renderW, renderH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

  const goom = new GoomCore(renderW, renderH, 0x12345678);
  goom.curState = STATES_CORE[0];
  goom.sound.goomLimit = 0.35;

  const goomText = new GoomText();

  window.addEventListener('resize', () => {
    const w = Math.max(320, window.innerWidth || 800);
    const h = Math.max(240, window.innerHeight || 600);
    if (w === renderW && h === renderH) return;
    renderW = w;
    renderH = h;
    canvas.width = w;
    canvas.height = h;
    goom.setResolution(w, h);
    gl.viewport(0, 0, w, h);
    gl.bindTexture(gl.TEXTURE_2D, frameTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  });

  // Web Audio setup for HUD buttons (Open Audio, Microphone, Synthesizer Demo)
  let audioCtx = null;
  let analyserL = null;
  let analyserR = null;
  let mediaElSource = null;
  let activeStream = null;
  let synthTimer = null;

  function ensureAudio() {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const splitter = audioCtx.createChannelSplitter(2);
      analyserL = audioCtx.createAnalyser();
      analyserR = audioCtx.createAnalyser();
      analyserL.fftSize = 1024;
      analyserR.fftSize = 1024;
      splitter.connect(analyserL, 0);
      splitter.connect(analyserR, 1);
      audioCtx._splitter = splitter;
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
  }

  function stopExtraSources() {
    if (activeStream) {
      activeStream.getTracks().forEach(t => t.stop());
      activeStream = null;
    }
    if (synthTimer) {
      clearInterval(synthTimer);
      synthTimer = null;
    }
  }

  const hud = document.getElementById('hud');
  if (hud) {
    const buttons = hud.querySelectorAll('button');
    const audioEl = hud.querySelector('audio');
    const statusEl = hud.querySelector('span, div:last-child');
    const fileInput = hud.querySelector('input[type="file"]') || (() => {
      const inp = document.createElement('input');
      inp.type = 'file';
      inp.accept = 'audio/*';
      inp.style.display = 'none';
      hud.appendChild(inp);
      return inp;
    })();

    if (audioEl) {
      audioEl.addEventListener('play', () => {
        ensureAudio();
        stopExtraSources();
        if (!mediaElSource) {
          mediaElSource = audioCtx.createMediaElementSource(audioEl);
          mediaElSource.connect(audioCtx._splitter);
          mediaElSource.connect(audioCtx.destination);
        }
      });
    }

    fileInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file || !audioEl) return;
      ensureAudio();
      stopExtraSources();
      audioEl.src = URL.createObjectURL(file);
      audioEl.play();
      const title = file.name.replace(/\.[^/.]+$/, '');
      if (statusEl) statusEl.textContent = title;
      goomText.triggerTrack('', title);
    });

    buttons.forEach((btn) => {
      const label = (btn.textContent || '').toLowerCase();
      if (label.includes('open')) {
        btn.onclick = () => fileInput.click();
      } else if (label.includes('mic')) {
        btn.onclick = async () => {
          ensureAudio();
          stopExtraSources();
          if (audioEl) audioEl.pause();
          activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          const micSrc = audioCtx.createMediaStreamSource(activeStream);
          micSrc.connect(audioCtx._splitter);
          if (statusEl) statusEl.textContent = 'Microphone Live';
          goomText.triggerTrack('Live Input', 'Microphone');
        };
      } else if (label.includes('synth')) {
        btn.onclick = () => {
          ensureAudio();
          stopExtraSources();
          if (audioEl) audioEl.pause();
          if (statusEl) statusEl.textContent = 'Synthesizer Demo';
          goomText.triggerTrack('Goom 2k4', 'Synthesizer Demo');
          const notes = [110, 130.81, 146.83, 164.81, 196, 220, 261.63];
          let step = 0;
          synthTimer = setInterval(() => {
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = step % 4 === 0 ? 'sawtooth' : 'triangle';
            osc.frequency.value = notes[step % notes.length] * (step % 8 === 0 ? 0.5 : 1);
            gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.22);
            osc.connect(gain);
            gain.connect(audioCtx._splitter);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.23);
            step++;
          }, 240);
        };
      }
    });
  }

  const pcmData = new Int16Array(1024);
  const floatL = new Float32Array(512);
  const floatR = new Float32Array(512);

  function frame() {
    requestAnimationFrame(frame);

    if (analyserL && analyserR) {
      analyserL.getFloatTimeDomainData(floatL);
      analyserR.getFloatTimeDomainData(floatR);
      for (let i = 0; i < 512; i++) {
        pcmData[i] = Math.max(-32768, Math.min(32767, (floatL[i] * 32767) | 0));
        pcmData[512 + i] = Math.max(-32768, Math.min(32767, (floatR[i] * 32767) | 0));
      }
    } else {
      pcmData.fill(0);
    }

    const outBuf = goom.update(pcmData, 0);

    if (goomText.displayTimer > 0) {
      goomText.displayTimer--;
      const cx = (renderW / 2) | 0;
      const cy = (renderH / 2) | 0;

      if (goomText.displayTimer > 4) {
        goomText.drawText(outBuf, renderW, renderH, cx, cy, goomText.currentTitle, 1, 1);
      } else {
        goomText.drawText(goom.p1, renderW, renderH, cx, cy, goomText.currentTitle, 1, 1);
      }
    }

    const pixelBytes = new Uint8Array(outBuf.buffer, outBuf.byteOffset, outBuf.byteLength);

    gl.useProgram(prog);
    gl.bindTexture(gl.TEXTURE_2D, frameTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, renderW, renderH, gl.RGBA, gl.UNSIGNED_BYTE, pixelBytes);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  requestAnimationFrame(frame);
})();
