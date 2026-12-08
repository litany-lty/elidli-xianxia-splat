"""视差验证：确认成片是「真 3D 泼溅」而非「2D 贴图动画」。

判据设计说明
------------
上一轮分析原作品时我用了「前景/背景位移比 < 1」。那个判据只对原作品的几何成立
（它的环绕中心比人物更近）。本作品相机绕 CENTER(z=-3.0) 环绕、人物在 z≈2.07
（比环绕中心更近），几何上前景必然动得「更多」。所以本轮改用严格判据：

  A. 深度相关视差存在：前景/背景位移比显著 ≠ 1
  B. 定量自洽：实测比值 与 由深度图+相机模型推算的预测比值 吻合
     预测比值 = (1 + D/z_fg) / (1 + D/z_bg)，D = 相机到环绕中心的距离
  C. 非平面：全图单应 RANSAC 内点率明显 < 100%
  D. 逐点相关：光流位移量 与 该点深度 存在显著相关
  E. 渲染稳定：相邻帧差无闪烁/排序抖动

前景/背景区域由深度图自动划分，不手工指定。
"""
import cv2, numpy as np, sys, glob, os

FRAMES = sys.argv[1] if len(sys.argv) > 1 else "frames"
D_ORBIT = 3.0          # 相机到环绕中心 CENTER 的距离（src/main.js 的 RADIUS）
Z_NEAR, Z_FAR = 2.0, 4.2

files = sorted(glob.glob(os.path.join(FRAMES, "[0-9]*.png")))
if not files:
    print("没有找到帧"); sys.exit(1)
N = cv2.imread(files[0]).shape[0]     # 自动适配帧尺寸（超采样抓帧为 2048，成片为 1024）
print(f"帧数 {len(files)}  {os.path.basename(files[0])} .. {os.path.basename(files[-1])}  帧尺寸 {N}x{N}")

d = np.load("assets/depth_v2.npy")
d = cv2.resize(d, (N, N), interpolation=cv2.INTER_LINEAR)
lo, hi = np.percentile(d, 1), np.percentile(d, 99)
dn = np.clip((d - lo) / (hi - lo), 0, 1)                       # 归一化 disparity，越大越近
z = 1.0 / (1.0 / Z_FAR + dn * (1.0 / Z_NEAR - 1.0 / Z_FAR))    # 深度，越大越远

inner = np.zeros((N, N), bool)
inner[int(N * 0.14):int(N * 0.86), int(N * 0.14):int(N * 0.86)] = True

fg_mask = (dn > np.percentile(dn[inner], 88)) & inner
bg_mask = (dn < np.percentile(dn[inner], 45)) & inner
fg_near = cv2.dilate(fg_mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
bg_mask &= ~fg_near

z_fg, z_bg = float(z[fg_mask].mean()), float(z[bg_mask].mean())
print(f"前景区 {fg_mask.sum()} px  平均深度 z={z_fg:.3f}（近）")
print(f"背景区 {bg_mask.sum()} px  平均深度 z={z_bg:.3f}（远）")

def load(i):
    return cv2.cvtColor(cv2.imread(files[i]), cv2.COLOR_BGR2GRAY)

def track(mask, t0, t1):
    g0, g1 = load(t0), load(t1)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=400, qualityLevel=0.01, minDistance=6,
                                 mask=mask.astype(np.uint8) * 255, blockSize=7)
    if p0 is None or len(p0) < 8:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    dv = (p1 - p0).reshape(-1, 2)[ok]
    return float(np.median(np.linalg.norm(dv, axis=1))) if len(dv) >= 8 else None

PAIRS = [(0, 60), (120, 180), (240, 300), (360, 420), (480, 540)]

print("\n=== A/B. 前景 vs 背景位移比，与几何预测对照 ===")
pred = (1 + D_ORBIT / z_fg) / (1 + D_ORBIT / z_bg)
print(f"  几何预测比值 = (1 + {D_ORBIT}/{z_fg:.3f}) / (1 + {D_ORBIT}/{z_bg:.3f}) = {pred:.3f}")
ratios = []
for t0, t1 in PAIRS:
    f, b = track(fg_mask, t0, t1), track(bg_mask, t0, t1)
    if f and b:
        ratios.append(f / b)
        print(f"  帧{t0:3d}->{t1:3d}: 前景 {f:6.2f}px  背景 {b:6.2f}px  比值 {f/b:.3f}")
m = float(np.mean(ratios))
err = abs(m - pred) / pred * 100
print(f"\n  实测比值均值 {m:.3f}  (范围 {min(ratios):.3f}~{max(ratios):.3f})")
print(f"  与几何预测 {pred:.3f} 的偏差 {err:.1f}%")
print(f"  A 判据：比值显著 ≠ 1           -> {'通过' if abs(m - 1) > 0.15 else '未通过'}  (实测 {m:.3f})")
print(f"  B 判据：实测与几何预测吻合(<15%) -> {'通过' if err < 15 else '未通过'}  (偏差 {err:.1f}%)")

print("\n=== C. 全图单应 RANSAC 内点率（平面运动应接近 100%）===")
inl = []
for t0, t1 in PAIRS:
    g0, g1 = load(t0), load(t1)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1500, qualityLevel=0.01, minDistance=6,
                                 mask=inner.astype(np.uint8) * 255, blockSize=7)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    s, dd = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    H, msk = cv2.findHomography(s.reshape(-1, 1, 2), dd.reshape(-1, 1, 2), cv2.RANSAC, 4.0)
    if H is None:
        print(f"  帧{t0:3d}->{t1:3d}: 无单应解"); continue
    r = msk.sum() / len(s); inl.append(r)
    print(f"  帧{t0:3d}->{t1:3d}: 匹配 {len(s):4d}  内点率 {100*r:5.1f}%")
mi = float(np.mean(inl))
print(f"\n  平均内点率 {100*mi:.1f}%")
print(f"  C 判据：明显 < 90%              -> {'通过' if mi < 0.9 else '未通过'}")

print("\n=== D. 逐点：光流位移量 vs 该点深度 相关性 ===")
g0, g1 = load(240), load(300)
p0 = cv2.goodFeaturesToTrack(g0, maxCorners=2500, qualityLevel=0.01, minDistance=5,
                             mask=inner.astype(np.uint8) * 255, blockSize=7)
p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
ok = st.ravel() == 1
pts = p0.reshape(-1, 2)[ok]
mag = np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1)
xi = np.clip(pts[:, 0].astype(int), 0, N - 1); yi = np.clip(pts[:, 1].astype(int), 0, N - 1)
zz = z[yi, xi]
from scipy.stats import spearmanr
rho, pval = spearmanr(zz, mag)
r = float(rho)
print(f"  跟踪 {len(pts)} 点   深度-位移 Spearman 秩相关 rho = {r:+.3f}  (p = {pval:.2e})")
print(f"  用秩相关而非 Pearson：位移 ∝ (1 + D/z) 是强非线性关系，且 3/4 的点挤在远处平坦区，")
print(f"  Pearson 线性相关会被严重低估；秩相关才对应「位移是否随深度单调变化」。")
print(f"  D 判据：|rho| > 0.3            -> {'通过' if abs(r) > 0.3 else '未通过'}")
qs = np.quantile(zz, [0, 0.25, 0.5, 0.75, 1.0])
print("  按深度分层的平均位移（应单调递减）：")
prev = None; mono = True
for i in range(4):
    sel = (zz >= qs[i]) & (zz <= qs[i + 1])
    v = mag[sel].mean()
    print(f"    z ∈ [{qs[i]:.2f},{qs[i+1]:.2f}]  {sel.sum():4d} 点  平均位移 {v:6.2f}px")
    if prev is not None and v > prev:
        mono = False
    prev = v
print(f"  单调性：{'通过（随深度递增而单调递减）' if mono else '未通过'}")

print("\n=== E. 渲染稳定性（闪烁 / 排序抖动）===")
diffs = [np.abs(load(t).astype(float) - load(t + 1).astype(float)).mean()
         for t in range(0, len(files) - 1, 50)]
print(f"  相邻帧 |Δ| 均值: {np.round(diffs, 2)}")
print(f"  E 判据：< 4                    -> {'通过' if max(diffs) < 4 else '未通过'}")

print("\n=== 结论 ===")
a_ok = abs(m - 1) > 0.15; b_ok = err < 15; c_ok = mi < 0.9; d_ok = abs(r) > 0.3; e_ok = max(diffs) < 4
print(f"  A 深度相关视差存在   {'✓' if a_ok else '✗'}")
print(f"  B 与几何预测定量吻合 {'✓' if b_ok else '✗'}")
print(f"  C 场景非平面         {'✓' if c_ok else '✗'}")
print(f"  D 位移随深度变化     {'✓' if d_ok else '✗'}")
print(f"  E 渲染稳定无闪烁     {'✓' if e_ok else '✗'}")
print(f"\n  判定：{'真 3D 高斯泼溅渲染，视差验证通过' if all([a_ok,b_ok,c_ok,d_ok,e_ok]) else '存在未通过项，见上'}")
