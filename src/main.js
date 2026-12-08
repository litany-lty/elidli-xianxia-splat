import * as THREE from 'three';
import { SparkRenderer, SplatMesh, SplatFileType, dyno } from '@sparkjsdev/spark';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

// 场景几何由 build_splats.py 构造：源相机在原点看向 -Z，fov 40，深度范围 z ∈ [-4.2, -2.0]
const FOV = 40;
const CENTER = new THREE.Vector3(0, 0, -3.0);
const RADIUS = 3.0;
const AXIS_X = 0.07;         // 人物中轴的世界 x（能量层绕它旋转）

export const DURATION = 25;  // 秒
export const FPS = 24;

// 流光动态参数
const FLOW_SPEED = THREE.MathUtils.degToRad(1.0);   // 能量层角速度：1°/s，25 秒共转 25°
const MOTE_COUNT = 720;

const params = new URLSearchParams(location.search);
const CAPTURE = params.has('capture');
const NOFX = params.has('nofx');   // 关掉特效，只留相机视差（用于干净验证）
const NOBOLT = params.has('nobolt'); // 只关闪电（用于 A/B 差分确认闪电是否画出来）
const RAW = params.get('raw');        // 原始底片对照：raw=1 全关，raw=2 只关调色，raw=3 只关深度衰减

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(window.innerWidth, window.innerHeight);
// 不做色调映射：ACES 在此会把画面洗白（实测亮度均值 110 -> 135，暗部对比与色彩全丢）
renderer.toneMapping = THREE.NoToneMapping;
document.body.appendChild(renderer.domElement);

const spark = new SparkRenderer({ renderer });
const scene = new THREE.Scene();
scene.add(spark);

const camera = new THREE.PerspectiveCamera(FOV, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 0, 0);
camera.lookAt(CENTER);

// 静态层：背景 + 人物 + 填充边
const splat = new SplatMesh({ url: './assets/scene.splat', fileType: SplatFileType.SPLAT });
scene.add(splat);

// 静态层深度衰减：越远越暗，让天空与远山退到后面。
// 原画天空自带大量细闪电，不压下去的话程序化电蛇只是又叠一层——实测天空近饱和像素会翻倍（3.2% → 6.8%），
// 整幅画面没有主次。压暗远景后，人物与电蛇才拿得到亮度预算。
// 用 clamp((zNear − z)/(zNear − zFar)) 而不是 smoothstep：GLSL 的 smoothstep 在 edge0 > edge1 时行为未定义。
const uAttNear = dyno.dynoConst('float', -3.55);
const uAttFar = dyno.dynoConst('float', -4.15);
const uAttMin = dyno.dynoConst('float', RAW === '1' || RAW === '3' ? 1.0 : 0.60);
const uZero = dyno.dynoConst('float', 0.0);
const uOne = dyno.dynoConst('float', 1.0);
splat.worldModifier = dyno.dynoBlock(
  { gsplat: dyno.Gsplat },
  { gsplat: dyno.Gsplat },
  ({ gsplat }) => {
    if (!gsplat) throw new Error('No gsplat input');
    const sp = dyno.splitGsplat(gsplat).outputs;
    const raw = dyno.div(dyno.sub(uAttNear, sp.z), dyno.sub(uAttNear, uAttFar));
    const t = dyno.clamp(raw, uZero, uOne);            // 0 = 近景，1 = 最远
    const k = dyno.mix(uOne, uAttMin, t);
    return { gsplat: dyno.combineGsplat({ gsplat, rgb: dyno.mul(sp.rgb, k) }) };
  },
);
splat.updateGenerator();

// 流光层：最亮的能量核心，贴在飘带上**不移动**，只让亮度沿角度方向行进
// -> 亮斑依次点亮，读起来就是"光顺着飘带流"。
// （首版用刚性旋转：亮斑会离开原来的飘带，变成绕人物转的火星，不是流光。）
const flow = new SplatMesh({ url: './assets/flow_energy.splat', fileType: SplatFileType.SPLAT });
scene.add(flow);

// 行进亮度波：phase = M*r - speed*t ，r 为到人物中轴的距离
// 波前从人物向外扩散，沿螺旋飘带读起来就是能量向外流淌。
// 不用角向波：GLSL 没有 atan2（只有双参 atan），dyno 直接发射 atan2 会编译失败。
const uTime = dyno.dynoFloat(0);
const uM = dyno.dynoConst('float', 4.0);      // 径向波数 rad/世界单位
const uSpeed = dyno.dynoConst('float', 0.9);  // 波速 rad/s -> 波前外扩约 0.22 世界单位/秒
const uAxis = dyno.dynoConst('float', AXIS_X);
const uHalf = dyno.dynoConst('float', 0.5);
const uGainLo = dyno.dynoConst('float', 0.45);  // 波谷增益：原 0.10 会让飘带在「熄灭」与「过曝」之间跳
const uGainHi = dyno.dynoConst('float', 1.90);  // 波峰增益：原 2.10；压太狠会丢掉手部光核这个焦点

flow.worldModifier = dyno.dynoBlock(
  { gsplat: dyno.Gsplat },
  { gsplat: dyno.Gsplat },
  ({ gsplat }) => {
    if (!gsplat) throw new Error('No gsplat input');
    const sp = dyno.splitGsplat(gsplat).outputs;   // 直接给出 x/y/z/rgb
    const dx = dyno.sub(sp.x, uAxis);
    const r = dyno.sqrt(dyno.add(dyno.mul(dx, dx), dyno.mul(sp.y, sp.y)));
    const phase = dyno.sub(dyno.mul(r, uM), dyno.mul(uTime, uSpeed));
    const w = dyno.add(dyno.mul(dyno.sin(phase), uHalf), uHalf);          // 0..1
    const gain = dyno.add(dyno.mul(w, dyno.sub(uGainHi, uGainLo)), uGainLo);
    return { gsplat: dyno.combineGsplat({ gsplat, rgb: dyno.mul(sp.rgb, gain) }) };
  },
);
flow.updateGenerator();

// ---------- 光粒：螺旋上升的发光微粒 ----------
const mRng = mulberry32(20261208);
const mBase = new Float32Array(MOTE_COUNT * 4);   // r, theta0, phase, riseSpeed
const mExtra = new Float32Array(MOTE_COUNT * 4);  // omega, size, flickerFreq, flickerPhase
const mCol = new Float32Array(MOTE_COUNT * 3);
const mPos = new Float32Array(MOTE_COUNT * 3);
const mSize = new Float32Array(MOTE_COUNT);
const mAlpha = new Float32Array(MOTE_COUNT);

const PALETTE = [
  [1.00, 0.86, 0.45],  // 金
  [1.00, 0.93, 0.70],  // 亮金
  [0.45, 0.95, 1.00],  // 青
  [0.85, 0.97, 1.00],  // 亮青
  [1.00, 1.00, 1.00],  // 白
];
for (let i = 0; i < MOTE_COUNT; i++) {
  mBase[i * 4 + 0] = 0.32 + Math.pow(mRng(), 0.8) * 1.45;      // 半径：收拢到人物周围，不散到四角
  mBase[i * 4 + 1] = mRng() * Math.PI * 2;                      // 初始角
  mBase[i * 4 + 2] = mRng();                                    // 高度相位
  mBase[i * 4 + 3] = 0.035 + mRng() * 0.06;                     // 上升速度（每秒占全高的比例）
  mExtra[i * 4 + 0] = (0.18 + mRng() * 0.5) * (mRng() < 0.8 ? 1 : -1); // 角速度，与流光同向为主
  mExtra[i * 4 + 1] = 0.009 + Math.pow(mRng(), 2.6) * 0.030;    // 世界尺寸
  mExtra[i * 4 + 2] = 1.2 + mRng() * 3.5;                      // 闪烁频率
  mExtra[i * 4 + 3] = mRng() * Math.PI * 2;                     // 闪烁相位
  const c = PALETTE[Math.floor(mRng() * PALETTE.length)];
  const k = 0.55 + mRng() * 0.45;
  mCol[i * 3 + 0] = c[0] * k; mCol[i * 3 + 1] = c[1] * k; mCol[i * 3 + 2] = c[2] * k;
}

const mGeo = new THREE.BufferGeometry();
mGeo.setAttribute('position', new THREE.BufferAttribute(mPos, 3));
mGeo.setAttribute('color', new THREE.BufferAttribute(mCol, 3));
mGeo.setAttribute('size', new THREE.BufferAttribute(mSize, 1));
mGeo.setAttribute('alpha', new THREE.BufferAttribute(mAlpha, 1));
mGeo.boundingSphere = new THREE.Sphere(CENTER.clone(), 6);

const mMat = new THREE.ShaderMaterial({
  uniforms: { uScale: { value: 1 } },
  vertexShader: `
    attribute float size; attribute float alpha; attribute vec3 color;
    varying vec3 vColor; varying float vAlpha;
    uniform float uScale;
    void main() {
      vColor = color; vAlpha = alpha;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = size * uScale / max(-mv.z, 0.05);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vColor; varying float vAlpha;
    void main() {
      vec2 d = gl_PointCoord - 0.5;
      float a = exp(-dot(d, d) * 18.0);   // 软光晕
      gl_FragColor = vec4(vColor * a * vAlpha, 1.0);
    }`,
  blending: THREE.AdditiveBlending,
  depthTest: false,
  depthWrite: false,
  transparent: true,
});
const motes = new THREE.Points(mGeo, mMat);
motes.frustumCulled = false;
motes.renderOrder = 90;                         // 同理：光粒也必须画在泼溅层之后
scene.add(motes);

// ---------- 漩涡层：脚下同心环 ----------
// 不用刚性旋转：泼溅位置是按深度图反投影出来的曲面而非平面圆盘，转起来会散成条纹。
// 改用「旋转亮瓣 + 径向涟漪」的亮度波（不动几何）：
//   cos(θ−ωt) = (dx·cos ωt + dz·sin ωt)/r   —— 恒等式，不需要 atan2（GLSL 没有 atan2）
// 亮瓣在圆盘平面内绕中心扫过，叠在静态同心环上，读起来就是漩涡在转。
const plane = await fetch('./assets/vortex_plane.json').then((r) => r.json());
const vCenter = new THREE.Vector3(...plane.center);
const vortex = new SplatMesh({ url: './assets/vortex.splat', fileType: SplatFileType.SPLAT });
scene.add(vortex);

const uVTime = dyno.dynoFloat(0);
const uVCx = dyno.dynoConst('float', vCenter.x);
const uVCz = dyno.dynoConst('float', vCenter.z);
const uVOmega = dyno.dynoConst('float', 2.4);    // 亮瓣角速度 rad/s
const uVM = dyno.dynoConst('float', 9.0);        // 径向涟漪波数
const uVSpeed = dyno.dynoConst('float', 2.2);    // 涟漪波速
const uVHalf = dyno.dynoConst('float', 0.5);
const uVLo = dyno.dynoConst('float', 0.28);   // 波谷增益
const uVHi = dyno.dynoConst('float', 1.04);   // 波峰增益：漩涡中心在原画里已接近纯白，任何明显 >1 的增益都会冲成一团白

vortex.worldModifier = dyno.dynoBlock(
  { gsplat: dyno.Gsplat },
  { gsplat: dyno.Gsplat },
  ({ gsplat }) => {
    if (!gsplat) throw new Error('No gsplat input');
    const sp = dyno.splitGsplat(gsplat).outputs;
    const dx = dyno.sub(sp.x, uVCx);
    const dz = dyno.sub(sp.z, uVCz);
    const r = dyno.sqrt(dyno.add(dyno.mul(dx, dx), dyno.mul(dz, dz)));
    const rSafe = dyno.add(r, dyno.dynoConst('float', 1e-4));
    const wt = dyno.mul(uVTime, uVOmega);
    const lobe = dyno.div(
      dyno.add(dyno.mul(dx, dyno.cos(wt)), dyno.mul(dz, dyno.sin(wt))),
      rSafe,
    );
    const ripple = dyno.sin(dyno.sub(dyno.mul(r, uVM), dyno.mul(uVTime, uVSpeed)));
    const mix = dyno.add(dyno.mul(lobe, dyno.dynoConst('float', 0.65)),
                         dyno.mul(ripple, dyno.dynoConst('float', 0.35)));
    const w = dyno.add(dyno.mul(mix, uVHalf), uVHalf);              // 0..1
    const gain = dyno.add(dyno.mul(w, dyno.sub(uVHi, uVLo)), uVLo);
    return { gsplat: dyno.combineGsplat({ gsplat, rgb: dyno.mul(sp.rgb, gain) }) };
  },
);
vortex.updateGenerator();

// ---------- 闪电：固定骨架 + 沿路径行进的横向波 -> 蛇形舞动 ----------
// 天空区在世界坐标里是 y∈[0.06,0.96]、x∈[-1.44,1.44]（z=-3.95 处的视锥），闪电必须落在这个范围内。
// 画框顶边在 z=-3.95 处对应世界 y=1.438；用户框的闪电在图像 y 0.01-0.165 -> 世界 y 1.41..0.86
// 顶端 1.41 在 t≈22s 时会投影到 NDC y=1.06（出画），降到 1.28 留出余量；底端相应下移到 0.76 保住长度。
const SKY_Z = -3.95, SKY_TOP = 1.28, SKY_BOT = 0.76;

// 四道闪电，只在各自劈下的窗口里存在（平时完全不画）。
// 每道的走向 / 长度 / 折角尺度 / 分支数都不同：早期四道全是「左上→右下」的同一种走势，
// 去掉斜坡后 slot1 与 slot2 的锯齿相关高达 0.877，并排看就是同一个形状。
// 现在左右两道方向相反（都朝中心人物的手收敛），另两道一长一短、折角一缓一锐。
const BOLT_SLOTS = [
  { t: 3.2,  x0: -1.06, x1: -0.50, amp: 0.26, br: 2 },   // 左上 → 向右下收敛，长、摆幅大
  { t: 9.7,  x0: 1.06,  x1: 0.52,  amp: 0.20, br: 1 },   // 右上 → 向左下收敛（反向）
  { t: 16.4, x0: -0.82, x1: -0.34, amp: 0.34, br: 3 },   // 短促尖锐，三条分支
  { t: 22.1, x0: 0.96,  x1: 0.44,  amp: 0.23, br: 1 },   // 右上 → 向左下，中等
];
const BOLT_MAX_BR = 3;
const BOLT_K = 6;                       // 骨架控制点 2^6+1 = 65 个
const BOLT_CTRL = (1 << BOLT_K) + 1;
const BOLT_N = 513;                     // 主干渲染点数：控制点之间线性插值
const BOLT_BR = 300;                     // 每条分支 300 点：点距必须小于核宽，否则渲染成虚线
const BOLT_PTS = BOLT_N + BOLT_MAX_BR * BOLT_BR;
const BOLT_MAX = BOLT_SLOTS.length * BOLT_PTS;
const BOLT_WAVE_K = 2.6;                 // 沿路径的整波数
const BOLT_WAVE_W = 9.0;                 // 波的角速度 rad/s -> 约 0.7 秒走完一个周期
const BOLT_WAVE_A = 0.105;               // 摆幅（世界单位）

const bPos = new Float32Array(BOLT_MAX * 3);
const bCol = new Float32Array(BOLT_MAX * 3);
const bSize = new Float32Array(BOLT_MAX);
const bAlpha = new Float32Array(BOLT_MAX);
const bGeo = new THREE.BufferGeometry();
bGeo.setAttribute('position', new THREE.BufferAttribute(bPos, 3));
bGeo.setAttribute('color', new THREE.BufferAttribute(bCol, 3));
bGeo.setAttribute('size', new THREE.BufferAttribute(bSize, 1));
bGeo.setAttribute('alpha', new THREE.BufferAttribute(bAlpha, 1));
bGeo.boundingSphere = new THREE.Sphere(CENTER.clone(), 8);
// 电蛇专用材质：细亮核 + 宽柔晕（暖白核 / 冷青晕），比光粒那种单一高斯点更有「能量」的质感。
// 精灵放大到约 24px（2048 下），核半径约 2px、晕半径约 10px —— 靠大精灵 + 陡核衰减做出「细芯粗晕」。
const boltMat = new THREE.ShaderMaterial({
  uniforms: { uScale: { value: 1 } },
  vertexShader: `
    attribute float size; attribute float alpha; attribute vec3 color;
    varying vec3 vColor; varying float vAlpha;
    uniform float uScale;
    void main() {
      vColor = color; vAlpha = alpha;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = size * uScale / max(-mv.z, 0.05);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vColor; varying float vAlpha;
    void main() {
      vec2 d = gl_PointCoord - 0.5;
      float r2 = dot(d, d);
      float core = exp(-r2 * 90.0);                  // 亮核：150 时核半宽只有 1.4-2px，对 2-4px 的点距会掉 30% 亮度 -> 读成虚线
      float halo = exp(-r2 * 6.0);                   // 宽柔晕
      vec3 c = vColor * core + vColor * vec3(0.70, 0.92, 1.0) * halo * 0.085;
      gl_FragColor = vec4(c * vAlpha, 1.0);
    }`,
  blending: THREE.AdditiveBlending,
  depthTest: false,
  depthWrite: false,
  transparent: true,
});
const bolts = new THREE.Points(bGeo, boltMat);
bolts.frustumCulled = false;
bolts.renderOrder = 100;                        // 必须最后画：泼溅层会把先画的点整片覆盖掉
scene.add(bolts);

function mulberry32b(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 每道闪电的固定骨架：中点位移法生成的分形锯齿（种子固定 -> 形状有身份，不会每帧乱跳）。
// 只位移到第 6 层（65 个控制点），再线性插值到 513 个渲染点：
// 继续往下位移会在 1.3px 尺度上产生亚像素锯齿，渲染出来是 bumpy 的珠串而不是干净的折线。
function boltSkeleton(s, x0, x1, amp0, nbr) {
  const rng = mulberry32b(9001 + s * 7717);
  const cx = new Float32Array(BOLT_CTRL), cy = new Float32Array(BOLT_CTRL);
  cx[0] = x0; cy[0] = SKY_TOP;
  cx[BOLT_CTRL - 1] = x1; cy[BOLT_CTRL - 1] = SKY_BOT;
  let step = BOLT_CTRL - 1, amp = amp0;
  while (step > 1) {
    const half = step >> 1;
    for (let i = half; i < BOLT_CTRL - 1; i += step) {
      cx[i] = (cx[i - half] + cx[i + half]) * 0.5 + (rng() - 0.5) * amp;
      cy[i] = (cy[i - half] + cy[i + half]) * 0.5 + (rng() - 0.5) * amp * 0.3;
    }
    step = half; amp *= 0.56;
  }
  const xs = new Float32Array(BOLT_N), ys = new Float32Array(BOLT_N);
  for (let i = 0; i < BOLT_N; i++) {
    const f = (i / (BOLT_N - 1)) * (BOLT_CTRL - 1);
    const k = Math.min(Math.floor(f), BOLT_CTRL - 2);
    const m = f - k;
    xs[i] = cx[k] + (cx[k + 1] - cx[k]) * m;
    ys[i] = cy[k] + (cy[k + 1] - cy[k]) * m;
  }
  const branches = [];
  for (let b = 0; b < nbr; b++) {
    // 分支从主干不同位置分出，并交替左右，避免两道分支叠在一起
    const s0 = 90 + Math.floor(((b + rng() * 0.8) / nbr) * 300);
    const dir = (b % 2 === 0 ? 1 : -1) * (rng() < 0.7 ? 1 : -1);
    const pts = new Float32Array(BOLT_BR * 2);
    let bx = xs[s0], by = ys[s0];
    for (let i = 0; i < BOLT_BR; i++) {
      bx += dir * (0.0008 + rng() * 0.0014);
      by -= 0.0008 + rng() * 0.0012;
      pts[i * 2] = bx; pts[i * 2 + 1] = by;
    }
    branches.push({ s0, pts });
  }
  return { xs, ys, branches };
}
const BOLT_SKEL = BOLT_SLOTS.map((sl, s) => boltSkeleton(s, sl.x0, sl.x1, sl.amp, sl.br));

// 劈下包络：极快起势 -> 带高频闪烁的持续期 -> 指数衰减。窗口约 1.6 秒，足够看清电蛇游动。
function strikeEnv(t, t0) {
  const d = t - t0;
  if (d < -0.05 || d > 1.9) return 0;
  if (d < 0.05) return (d + 0.05) / 0.10;
  if (d < 0.85) return 0.86 + 0.14 * Math.sin(d * 42);
  return 0.86 * Math.exp(-(d - 0.85) / 0.34);
}

function updateBolts(t) {
  let w = 0;
  let strike = 0;
  for (let s = 0; s < BOLT_SLOTS.length; s++) {
    const env = strikeEnv(t, BOLT_SLOTS[s].t);
    strike = Math.max(strike, env);
    if (env < 0.004) continue;            // 不在劈下窗口内：这道闪电完全不画（不留常驻的灰虚线）
    const sk = BOLT_SKEL[s];
    const ph = BOLT_WAVE_W * t + s * 1.7;
    // 每 1/24 秒换一次的细碎抖动（只影响亮度与亚像素位置，不改形状）
    const rng = mulberry32b((s + 1) * 7919 + Math.floor(t * 24) * 104729);
    const put = (x, y, u, wd) => {
      bPos[w * 3 + 0] = x; bPos[w * 3 + 1] = y; bPos[w * 3 + 2] = SKY_Z + (rng() - 0.5) * 0.04;
      const k = wd * (0.85 + 0.15 * rng());
      bCol[w * 3 + 0] = 1.0 * k; bCol[w * 3 + 1] = 0.93 * k; bCol[w * 3 + 2] = 0.72 * k;   // 暖金白，贴原画闪电的色
      bSize[w] = 0.034 * (0.55 + 0.45 * wd);          // 大精灵：晕要靠它撑开
      // alpha 的随机幅度必须小：0.50+0.30*rng 会让亮度沿线起伏，读成一串珠子而不是连续电弧
      bAlpha[w] = env * (0.50 + 0.06 * rng()) * (0.4 + 0.6 * wd);
      w++;
    };
    for (let i = 0; i < BOLT_N; i++) {
      const u = i / (BOLT_N - 1);
      const e = Math.sin(Math.PI * u);                                  // 两端锚定，中段摆动
      const wob = BOLT_WAVE_A * e * Math.sin(BOLT_WAVE_K * 2 * Math.PI * u - ph);
      put(sk.xs[i] + wob + (rng() - 0.5) * 0.004, sk.ys[i] + (rng() - 0.5) * 0.003, u, 1.0);
    }
    for (const br of sk.branches) {
      const u0 = br.s0 / (BOLT_N - 1);
      for (let i = 0; i < BOLT_BR; i++) {
        const u = Math.min(1, u0 + (i / BOLT_BR) * 0.22);
        const e = Math.sin(Math.PI * u);
        const wob = BOLT_WAVE_A * e * Math.sin(BOLT_WAVE_K * 2 * Math.PI * u - ph);
        const fade = 1 - i / BOLT_BR;                                    // 分支越远越细
        put(br.pts[i * 2] + wob + (rng() - 0.5) * 0.004, br.pts[i * 2 + 1], u, 0.52 + 0.30 * fade);  // 分支下限不能太低：0.35 时核太窄会散成虚线
      }
    }
  }
  for (let i = w; i < BOLT_MAX; i++) bAlpha[i] = 0;      // 未激活的点必须清零，否则会留下上一道闪电的残影
  bGeo.attributes.position.needsUpdate = true;
  bGeo.attributes.color.needsUpdate = true;
  bGeo.attributes.size.needsUpdate = true;
  bGeo.attributes.alpha.needsUpdate = true;
  return strike;
}


const Y_MIN = -1.7, Y_MAX = 1.95;

// 调试探针：读出当前帧闪电点的数量、亮度与屏幕坐标（只读，不改渲染）
window.__boltDebug = () => {
  let n = 0, aMax = 0, sMax = 0;
  const v = new THREE.Vector3();
  let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
  for (let i = 0; i < BOLT_MAX; i++) {
    if (bAlpha[i] <= 0.01) continue;
    n++; aMax = Math.max(aMax, bAlpha[i]); sMax = Math.max(sMax, bSize[i]);
    v.set(bPos[i * 3], bPos[i * 3 + 1], bPos[i * 3 + 2]).project(camera);
    x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y);
  }
  return {
    active: n, alphaMax: +aMax.toFixed(3), sizeMax: +sMax.toFixed(4),
    ndc: n ? [x0, x1, y0, y1].map((q) => +q.toFixed(3)) : null,
    visible: bolts.visible, uScale: mMat.uniforms.uScale.value,
    drawRange: bGeo.drawRange, count: bGeo.attributes.position.count,
    firstPos: [bPos[0], bPos[1], bPos[2]],
    sceneKids: scene.children.map((c) => `${c.type}:${c.visible ? 1 : 0}`),
  };
};

function updateMotes(t, w) {
  mMat.uniforms.uScale.value = w / (2 * Math.tan(THREE.MathUtils.degToRad(FOV) / 2));
  for (let i = 0; i < MOTE_COUNT; i++) {
    const r = mBase[i * 4], th0 = mBase[i * 4 + 1], ph = mBase[i * 4 + 2], vs = mBase[i * 4 + 3];
    const om = mExtra[i * 4], sz = mExtra[i * 4 + 1], ff = mExtra[i * 4 + 2], fp = mExtra[i * 4 + 3];
    let h = (ph + vs * t) % 1; if (h < 0) h += 1;
    const ang = th0 + om * t;
    const rr = r * (1.0 - 0.25 * h);   // 半径随高度收拢，形成向上的光柱感
    mPos[i * 3 + 0] = rr * Math.cos(ang);
    mPos[i * 3 + 1] = Y_MIN + h * (Y_MAX - Y_MIN);
    mPos[i * 3 + 2] = CENTER.z + rr * Math.sin(ang) * 0.55;
    const edge = Math.min(h / 0.12, (1 - h) / 0.12, 1);   // 两端淡入淡出
    const flick = 0.55 + 0.45 * Math.sin(t * ff + fp);
    mAlpha[i] = edge * flick * 0.34;   // 提到泼溅层之上后要压一档，否则满屏雪点
    mSize[i] = sz * (0.8 + 0.4 * flick);
  }
  mGeo.attributes.position.needsUpdate = true;
  mGeo.attributes.alpha.needsUpdate = true;
  mGeo.attributes.size.needsUpdate = true;
}

// ---------- 后期：辉光只吃最亮的法术能量，并随时间呼吸 + 闪电闪烁 ----------
const composer = new EffectComposer(renderer);
composer.setPixelRatio(1);
composer.setSize(window.innerWidth, window.innerHeight);
composer.addPass(new RenderPass(scene, camera));
// 辉光只吃最亮的法术能量：原 0.22 + 0.34*strike 在闪电时把整幅画面罩上一层雾
// （实测天空均值 111.7 → 121.7），现在只留一层很薄的呼吸感。
const BLOOM_BASE = 0.20;
const bloom = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  BLOOM_BASE,  // strength
  0.44,        // radius
  0.90,        // threshold
);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// 成片调色（放在 OutputPass 之后，在 sRGB 空间里做）：暗角把视线收向人物，S 曲线拉开明暗。
// 这是「艺术感」最省的一档：画面本身高调、到处都亮，不压边角就没有呼吸的地方。
const gradePass = new ShaderPass({
  uniforms: {
    tDiffuse: { value: null },
    uVig: { value: 0.22 },       // 暗角强度
    uContrast: { value: 1.05 },  // 对比
    uPivot: { value: 0.45 },     // 对比支点：略低于中灰，避免把暗部压死
  },
  vertexShader: `
    varying vec2 vUv;
    void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
    uniform sampler2D tDiffuse; uniform float uVig; uniform float uContrast; uniform float uPivot;
    varying vec2 vUv;
    void main() {
      vec4 c = texture2D(tDiffuse, vUv);
      vec2 d = vUv - vec2(0.5, 0.54);                 // 中心略偏下：底部云海本来就暗，少压一点；天空已经靠深度衰减压过了
      float v = 1.0 - uVig * smoothstep(0.26, 0.92, length(d) * 1.35);
      c.rgb *= v;
      c.rgb = (c.rgb - uPivot) * uContrast + uPivot;
      gl_FragColor = vec4(clamp(c.rgb, 0.0, 1.0), 1.0);
    }`,
});
gradePass.enabled = !(RAW === '1' || RAW === '2');
composer.addPass(gradePass);

function pulse(t, c, w) { const d = (t - c) / w; return Math.exp(-d * d); }

function applyEffects(t) {
  if (NOFX) { bloom.strength = BLOOM_BASE; motes.visible = false; bolts.visible = false; return; }
  uTime.value = t;                                      // 流光亮度波行进
  updateMotes(t, renderer.domElement.height);            // 光粒螺旋上升
  boltMat.uniforms.uScale.value = mMat.uniforms.uScale.value;
  uVTime.value = t;                                     // 漩涡旋转亮瓣 + 涟漪
  const strike = NOBOLT ? 0 : updateBolts(t);            // 电蛇扭动
  bolts.visible = !NOBOLT;
  const breathe = 0.035 * Math.sin((2 * Math.PI * t) / 6.0);  // 6 秒一次呼吸
  bloom.strength = BLOOM_BASE + breathe + 0.14 * strike;  // 辉光呼吸 + 闪电时略提亮
}

// 确定性时间轴：第 t 秒长什么样是纯函数，录制才能逐帧精确、可复现
function renderAt(t) {
  const u = Math.min(Math.max(t / DURATION, 0), 1);
  const e = u * u * (3 - 2 * u); // smoothstep 缓入缓出

  const yaw = THREE.MathUtils.lerp(-0.14, 0.14, e); // ±8° 环绕
  const pitch = THREE.MathUtils.lerp(-0.03, 0.03, e); // ±1.7° 俯仰
  const dist = THREE.MathUtils.lerp(RADIUS * 1.04, RADIUS * 0.98, e); // 轻微推近

  camera.position.set(
    CENTER.x + dist * Math.sin(yaw) * Math.cos(pitch),
    CENTER.y + dist * Math.sin(pitch),
    CENTER.z + dist * Math.cos(yaw) * Math.cos(pitch),
  );
  camera.lookAt(CENTER);
  applyEffects(t);
  composer.render();
}

window.renderAt = renderAt;
window.__meta = { duration: DURATION, fps: FPS, flowWave: { M: 4.0, speed: 1.2, radial: true }, motes: MOTE_COUNT };

await splat.asyncInitialize({ url: './assets/scene.splat', fileType: SplatFileType.SPLAT });
await flow.asyncInitialize({ url: './assets/flow_energy.splat', fileType: SplatFileType.SPLAT });
await vortex.asyncInitialize({ url: './assets/vortex.splat', fileType: SplatFileType.SPLAT });
window.__ready = true;

if (CAPTURE) {
  renderAt(0);
} else {
  // 交互模式：鼠标拖拽环绕，动画按真实时钟循环播放
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(CENTER);
  controls.enableDamping = true;
  controls.minDistance = 1.2;
  controls.maxDistance = 8;
  controls.update();

  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    controls.update();
    applyEffects(clock.getElapsedTime() % DURATION);
    composer.render();
  });

  window.addEventListener('resize', () => {
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
  });
}
