"""视差验证 v3：用真实泼溅几何 + 已知相机轨迹，逐点预测位移并与实测光流对比。

为什么换掉 v2 的做法
--------------------
v2 用「深度图 + 相机模型」推算前景/背景位移比，再与实测对比。新资产下它失败了
（实测 0.819 vs 预测 1.332，偏差 38.5%，分箱还非单调）。原因有两个：
  1. 深度图与实际泼溅几何不完全一致（背景层在前景遮挡区被推到邻域最远深度）
  2. 光流在暗部低纹理区容易跟错，区域均值被污染

v3 改成直接检验，不再依赖深度图做中介：
  把 scene.splat 的真实泼溅中心栅格化成深度缓冲 -> 对每个被跟踪的特征点，
  用已知相机轨迹算出它在下一帧应该出现在哪 -> 与实测光流位置比较。
  误差小 => 视频里的运动就是三维场景在该相机轨迹下的真实投影。

判据：
  A. 实测位移与三维预测位移的误差（应该只有几像素）
  B. 实测位移场与预测位移场相关性（应该很高）
  C. 全图单应内点率（平面运动应接近 100%，真 3D 应明显更低）
  D. 渲染稳定（相邻帧无闪烁 / 排序抖动）
"""
import cv2, numpy as np, sys, glob, os, json

FRAMES = sys.argv[1] if len(sys.argv) > 1 else "frames"
SPLAT = sys.argv[2] if len(sys.argv) > 2 else "assets/scene.splat"
DURATION, FPS = 25, 24
CENTER = np.array([0.0, 0.0, -3.0])
RADIUS = 3.0
FOV = 40.0

files = sorted(glob.glob(os.path.join(FRAMES, "[0-9]*.png")))
if not files:
    print("没有找到帧"); sys.exit(1)
W = cv2.imread(files[0]).shape[0]
print(f"帧数 {len(files)}  帧尺寸 {W}x{W}  泼溅资产 {SPLAT}")

# ---------- 相机模型（与 src/main.js 的 renderAt 完全一致）----------
def cam_pose(t):
    u = min(max(t / DURATION, 0.0), 1.0)
    e = u * u * (3 - 2 * u)
    yaw = -0.14 + (0.14 - (-0.14)) * e
    pitch = -0.03 + (0.03 - (-0.03)) * e
    dist = (RADIUS * 1.04) + (RADIUS * 0.98 - RADIUS * 1.04) * e
    pos = CENTER + dist * np.array([np.sin(yaw) * np.cos(pitch),
                                    np.sin(pitch),
                                    np.cos(yaw) * np.cos(pitch)])
    fwd = CENTER - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, right, up, fwd

TANH = np.tan(np.radians(FOV) / 2)

def project(P, pose):
    pos, right, up, fwd = pose
    v = P - pos
    xc, yc, zc = v @ right, v @ up, v @ fwd
    ok = zc > 1e-6
    zs = np.where(ok, zc, 1e-6)
    px = (xc / zs / TANH * 0.5 + 0.5) * W
    py = (0.5 - yc / zs / TANH * 0.5) * W
    return px, py, zc, ok

def backproject(px, py, zc, pose):
    pos, right, up, fwd = pose
    ndc_x = (px / W - 0.5) * 2 * TANH
    ndc_y = (0.5 - py / W) * 2 * TANH
    return pos + right * (ndc_x * zc)[:, None] + up * (ndc_y * zc)[:, None] + fwd * zc[:, None]

# ---------- 用真实泼溅中心栅格化深度缓冲（t = 中位时刻的相机）----------
t_mid = DURATION / 2
pose_mid = cam_pose(t_mid)
rec = np.fromfile(SPLAT, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3),
                                ("rgba", "u1", 4), ("rot", "u1", 4)])
P = rec["pos"].astype(np.float64)
print(f"泼溅数 {len(P):,}")
px, py, zc, ok = project(P, pose_mid)
xi, yi = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
inb = ok & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < W)
zbuf = np.full(W * W, np.inf, np.float64)
np.minimum.at(zbuf, yi[inb] * W + xi[inb], zc[inb])
zbuf = zbuf.reshape(W, W)
cov = np.isfinite(zbuf).mean()
print(f"深度缓冲覆盖率 {100*cov:.1f}%  深度范围 {zbuf[np.isfinite(zbuf)].min():.3f} ~ {zbuf[np.isfinite(zbuf)].max():.3f}")

_by_num = {int(os.path.splitext(os.path.basename(f))[0]): f for f in files}
_CLAHE = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
def load(i):
    g = cv2.cvtColor(cv2.imread(_by_num[i]), cv2.COLOR_BGR2GRAY)
    return _CLAHE.apply(g)

# ---------- 逐点：实测光流 vs 三维预测位移 ----------
PAIRS = [(60, 120), (180, 240), (300, 360), (420, 480), (520, 580)]
inner = np.zeros((W, W), np.uint8)
m = int(W * 0.14)
inner[m:W - m, m:W - m] = 255

print("\n=== A/B. 实测光流位移 vs 三维几何预测位移 ===")
all_meas, all_pred, all_err = [], [], []
for t0, t1 in PAIRS:
    g0, g1 = load(t0), load(t1)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1200, qualityLevel=0.01, minDistance=7,
                                 mask=inner, blockSize=7)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(25, 25), maxLevel=4)
    okf = st.ravel() == 1
    a = p0.reshape(-1, 2)[okf]; b = p1.reshape(-1, 2)[okf]
    ai, bi = np.round(a[:, 0]).astype(int), np.round(a[:, 1]).astype(int)
    zz = zbuf[bi, ai]
    good = np.isfinite(zz)
    a, b, zz = a[good], b[good], zz[good]
    if len(a) < 20:
        print(f"  帧{t0}->{t1}: 有效点不足"); continue

    pose0, pose1 = cam_pose(t0 / FPS), cam_pose(t1 / FPS)
    P3 = backproject(a[:, 0], a[:, 1], zz, pose0)      # 用 t0 相机反投影出三维点
    qx, qy, _, _ = project(P3, pose1)                  # 用 t1 相机投影回去
    pred = np.stack([qx, qy], -1) - a
    meas = b - a
    err = np.linalg.norm(meas - pred, axis=1)
    mag = np.linalg.norm(meas, axis=1)
    sel = mag > 2.0                                    # 只统计确实在动的点
    all_meas.append(meas[sel]); all_pred.append(pred[sel]); all_err.append(err[sel])
    print(f"  帧{t0:3d}->{t1:3d}: {sel.sum():4d} 点  实测位移中位 {np.median(mag[sel]):6.2f}px  "
          f"预测位移中位 {np.median(np.linalg.norm(pred[sel],axis=1)):6.2f}px  "
          f"误差中位 {np.median(err[sel]):5.2f}px  误差/位移 {np.median(err[sel]/mag[sel]):.3f}")

meas = np.concatenate(all_meas); pred = np.concatenate(all_pred); err = np.concatenate(all_err)
mm, pm = np.linalg.norm(meas, axis=1), np.linalg.norm(pred, axis=1)
print(f"\n  合计 {len(meas)} 点")
print(f"  误差中位 {np.median(err):.2f}px   p90 {np.percentile(err,90):.2f}px")
print(f"  误差/位移 中位 {np.median(err/mm):.3f}   （1.0 表示预测完全没用；0 表示完全吻合）")
print(f"  位移量相关系数 {np.corrcoef(mm, pm)[0,1]:.3f}")
print(f"  A 判据：误差/位移 < 0.35      -> {'通过' if np.median(err/mm) < 0.35 else '未通过'}")
print(f"  B 判据：位移量相关 > 0.6       -> {'通过' if np.corrcoef(mm, pm)[0,1] > 0.6 else '未通过'}")

print("\n=== C. 全图单应 RANSAC 内点率（平面运动应接近 100%）===")
inl = []
for t0, t1 in PAIRS:
    g0, g1 = load(t0), load(t1)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1500, qualityLevel=0.01, minDistance=7,
                                 mask=inner, blockSize=7)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(25, 25), maxLevel=4)
    okf = st.ravel() == 1
    s, dd = p0.reshape(-1, 2)[okf], p1.reshape(-1, 2)[okf]
    H, msk = cv2.findHomography(s.reshape(-1, 1, 2), dd.reshape(-1, 1, 2), cv2.RANSAC, 4.0)
    if H is None:
        print(f"  帧{t0:3d}->{t1:3d}: 无单应解"); continue
    r = msk.sum() / len(s); inl.append(r)
    print(f"  帧{t0:3d}->{t1:3d}: 匹配 {len(s):4d}  内点率 {100*r:5.1f}%")
mi = float(np.mean(inl))
print(f"  平均内点率 {100*mi:.1f}%   C 判据：< 90% -> {'通过' if mi < 0.9 else '未通过'}")

print("\n=== D. 渲染稳定性（闪烁 / 排序抖动）===")
_consec = sorted(n for n in _by_num if (n + 1) in _by_num)
diffs = [np.abs(load(t).astype(float) - load(t + 1).astype(float)).mean() for t in _consec]
if not diffs:
    diffs = [float('nan')]; print("  （稀疏帧集，无相邻帧对，跳过稳定性检查）")
print(f"  相邻帧 |Δ| 均值: {np.round(diffs, 2)}")
print(f"  D 判据：< 4 -> {'通过' if max(diffs) < 4 else ('跳过' if diffs[0] != diffs[0] else '未通过')}")

print("\n=== 结论 ===")
a_ok = np.median(err/mm) < 0.35
b_ok = np.corrcoef(mm, pm)[0,1] > 0.6
c_ok = mi < 0.9
d_ok = max(diffs) < 4
print(f"  A 实测位移 = 三维几何投影  {'✓' if a_ok else '✗'}   (误差/位移 {np.median(err/mm):.3f})")
print(f"  B 位移量与几何预测高度相关  {'✓' if b_ok else '✗'}   (r = {np.corrcoef(mm, pm)[0,1]:.3f})")
print(f"  C 场景非平面                {'✓' if c_ok else '✗'}   (单应内点率 {100*mi:.1f}%)")
print(f"  D 渲染稳定无闪烁            {'✓' if d_ok else '✗'}   (相邻帧差最大 {max(diffs):.2f})")
print(f"\n  判定：{'真 3D 高斯泼溅渲染，视差验证通过' if all([a_ok,b_ok,c_ok,d_ok]) else '存在未通过项，见上'}")
