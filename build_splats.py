"""由单张图 + 单目深度 生成 3D 高斯泼溅资产（双层 LDI + 反射填充边）。

质感升级版（v2）相对 v1 的改动
------------------------------
  - 内容分辨率 SRC 1024 -> 1536：泼溅密度 2.25 倍，源图 4096 的细节不再被过度降采样
  - 泼溅尺度 scale_k 2.0/1.8 -> 1.0/1.0：v1 的 sigma=2.0 像素足迹相当于对源图做 sigma=2 的
    高斯卷积，实测只保留源图 3.9% 的清晰度（最高频带仅 9.8%）。降到 1.0 后在 1024 输出上
    等效 sigma≈0.67px，接近训练过的 3DGS 的抗锯齿下限（0.3px^2 -> sigma 0.55px）
  - 深度来自更大的模型（depth_v2.npy），几何更准
  - 填充边单独以半分辨率生成（sigma 翻倍），省掉约 25% 的低价值泼溅

其余设计沿用 v1：
  - 背景层整幅 + 前景遮挡区 inpaint 补全 -> 环绕时人物移开不露洞
  - 前景层只取实体人物（开运算去细丝 + 只留大连通域），硬边 alpha，公告板定向
  - 位置与尺度加固定种子抖动，打破规则网格与屏幕像素网格的拍频莫尔纹
  - 反射填充边消除环绕黑边
"""
import numpy as np, cv2, os, sys
from scipy.spatial.transform import Rotation as R

# ---------------- 配置 ----------------
SRC = int(os.environ.get("SRC", 1536))      # 原始内容分辨率
PAD = int(os.environ.get("PAD", 168))       # 每侧反射填充像素
DEPTH = os.environ.get("DEPTH", "assets/depth_v2.npy")
BG_K = float(os.environ.get("BG_K", 1.0))   # 背景层泼溅尺度（像素足迹倍数）
FG_K = float(os.environ.get("FG_K", 1.0))
THIN = float(os.environ.get("THIN", 0.6))   # 厚度轴倍数
OUT = os.environ.get("OUT", "assets/scene.splat")
# --------------------------------------

FOV = 40.0
f = (SRC / 2) / np.tan(np.radians(FOV) / 2)
Z_NEAR, Z_FAR = 2.0, 4.2
FG_THRESH = 0.55

print(f"SRC={SRC} PAD={PAD} BG_K={BG_K} FG_K={FG_K} THIN={THIN} depth={DEPTH}")
print(f"f={f:.1f}px  fov={FOV}  z in [{Z_NEAR},{Z_FAR}]")

# ---------- 读图与深度 ----------
img = cv2.imread(os.environ.get("SRC_IMG", "xianxia-casting-spell.jpg"))
img = cv2.resize(img, (SRC, SRC), interpolation=cv2.INTER_AREA)
rgb = img[:, :, ::-1].astype(np.float32) / 255.0

d = np.load(DEPTH)
d = cv2.resize(d, (SRC, SRC), interpolation=cv2.INTER_LINEAR)
lo, hi = np.percentile(d, 1), np.percentile(d, 99)
dn = np.clip((d - lo) / (hi - lo), 0, 1)
z = 1.0 / (1.0 / Z_FAR + dn * (1.0 / Z_NEAR - 1.0 / Z_FAR))

# ---------- 分层（内容区）----------
dn2 = (1.0 / z - 1.0 / Z_FAR) / (1.0 / Z_NEAR - 1.0 / Z_FAR)
fg_raw = (dn2 > FG_THRESH).astype(np.uint8)
fg_open = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(fg_open, connectivity=8)
big = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] > 0.002 * SRC * SRC]
fg = np.isin(lab, big).astype(np.uint8)
fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
print(f"前景：原始 {100*fg_raw.mean():.1f}% -> 开运算 {100*fg_open.mean():.1f}% -> 实体人物 {100*fg.mean():.1f}%  ({len(big)} 个大连通域)")

fg_dil = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

# ---------- 能量层（流光）分割 ----------
# 只取最亮的能量核心，单独成层，在场景里绕人物中轴旋转 -> 亮斑沿飘带滑动 = 流光。
# 静态层保留完整能量、不抠除也不 inpaint：稀疏不规则掩码一旦抠掉再旋转会碎成斑块，
# 首版就是这么做的，实测画面反而变脏（符文圈被打碎）。
# 仍需排除人物本体与中轴上的指尖/脚下光团（它们跟手势走，旋转走会让手臂指向空处）。
ENERGY = os.environ.get("ENERGY", "1") == "1"
FLOW_OUT = os.environ.get("FLOW_OUT", "assets/flow_energy.splat")
if ENERGY:
    hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    Hh, Ss, Vv = hsv[..., 0] * 2.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    gold = (Hh >= 18) & (Hh <= 58) & (Ss > 0.42) & (Vv > 0.62)
    cyan = (Hh >= 165) & (Hh <= 205) & (Ss > 0.30) & (Vv > 0.52)
    energy = (gold | cyan) & (fg_dil == 0)
    ys, xs = np.nonzero(fg)
    cx_axis = float(xs.mean()) if len(xs) else SRC / 2
    yy, xx = np.mgrid[0:SRC, 0:SRC].astype(np.float32)
    axis = np.abs(xx - cx_axis) < 0.105 * SRC
    energy &= ~axis
    energy = cv2.morphologyEx(energy.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    print(f"流光层（亮核心）：金 {100*gold.mean():.1f}%  青 {100*cyan.mean():.1f}%  "
          f"去人物与中轴后 {100*energy.mean():.1f}%  (中轴 x={cx_axis:.0f})")
else:
    energy = np.zeros((SRC, SRC), np.uint8)

# ---------- 漩涡层：脚下同心环，绕它所在平面的法线旋转 ----------
VORTEX = os.environ.get("VORTEX", "1") == "1"
VORTEX_OUT = os.environ.get("VORTEX_OUT", "assets/vortex.splat")
if VORTEX:
    cx, cy, ax, ay = 0.52 * SRC, 0.825 * SRC, 0.265 * SRC, 0.088 * SRC
    ell = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2
    vortex_soft = np.clip((1.0 - ell) / 0.22, 0, 1).astype(np.float32)
    vortex_dil = cv2.dilate((vortex_soft > 0).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    print(f"漩涡层 {100*(vortex_soft>0.02).mean():.2f}%  中心 ({cx:.0f},{cy:.0f})  半轴 ({ax:.0f},{ay:.0f})")
else:
    vortex_soft = np.zeros((SRC, SRC), np.float32)
    vortex_dil = np.zeros((SRC, SRC), np.uint8)

# 静态背景层：人物与漩涡都抠掉并补全（漩涡旋转走后才不会露重影）
inpaint_mask = (fg_dil * 255).astype(np.uint8)
if VORTEX:
    inpaint_mask = np.maximum(inpaint_mask, (vortex_dil * 255).astype(np.uint8))
bg_rgb = cv2.inpaint((rgb * 255).astype(np.uint8), inpaint_mask, 11, cv2.INPAINT_TELEA)
bg_rgb = bg_rgb.astype(np.float32) / 255.0
z_far_nb = cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
z_bg = np.where(fg_dil > 0, z_far_nb, z)
z_bg = cv2.GaussianBlur(z_bg, (0, 0), 10)
fg_soft = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 1.0)

cv2.imwrite("assets/dbg_mask.png", fg_dil * 255)
cv2.imwrite("assets/dbg_bg_inpaint.png", (bg_rgb[:, :, ::-1] * 255).astype(np.uint8))

# ---------- 几何 ----------
def backproject(zmap, size, px=1.0, off=0.0):
    """px：每个像素对应的全分辨率像素数（半分辨率环用 2.0）
    off：全分辨率填充画布坐标 -> 内容区坐标 的偏移（内容区原点 = 填充画布的 PAD 处）"""
    v, u = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (u * px - off - SRC / 2) / f * zmap
    y = -(v * px - off - SRC / 2) / f * zmap
    return np.stack([x, y, -zmap], -1)

def normals_from(P):
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
    n = np.cross(du, dv)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    n[n[..., 2] < 0] *= -1
    return n

def billboard_normals(P):
    return -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9)

def pack(P, N, col, alpha, sel, foot, scale_k, thin, rng, jitter, srand):
    t1 = np.cross(N, np.array([0, 1, 0], np.float32))
    t1 /= (np.linalg.norm(t1, axis=-1, keepdims=True) + 1e-9)
    t2 = np.cross(N, t1)
    Rm = np.stack([t1, t2, N], -1)
    scales = np.stack([foot * scale_k, foot * scale_k, foot * thin], -1)

    Pm, Sm, Cm, Am, Rs = P[sel], scales[sel], col[sel], alpha[sel], Rm[sel]
    n = len(Pm)
    if jitter > 0:
        j = rng.uniform(-jitter, jitter, size=(n, 2)).astype(np.float32)
        ft = foot[sel].reshape(-1, 1)
        Pm = Pm + (Rs[:, :, 0] * j[:, 0:1] + Rs[:, :, 1] * j[:, 1:2]) * ft
    if srand > 0:
        Sm = Sm * rng.uniform(1.0 - srand, 1.0 + srand, size=(n, 1)).astype(np.float32)

    q = R.from_matrix(Rs.reshape(-1, 3, 3)).as_quat()
    qwxyz = np.stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]], -1)
    rec = np.zeros(n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3),
                             ("rgba", "u1", 4), ("rot", "u1", 4)])
    rec["pos"] = Pm; rec["scale"] = Sm
    rec["rgba"] = np.concatenate([Cm * 255, Am.reshape(-1, 1) * 255], -1).clip(0, 255).astype(np.uint8)
    rec["rot"] = np.clip(np.round(qwxyz * 128 + 128), 0, 255).astype(np.uint8)
    return rec

rng = np.random.default_rng(20261208)   # 固定种子 -> 产物可复现
layers = []

# ---------- 层 A：内容区背景（全分辨率）----------
z_bg_n = cv2.GaussianBlur(z_bg, (0, 0), 20)
P = backproject(z_bg, SRC)
N = normals_from(backproject(z_bg_n, SRC))
layers.append(pack(P, N, bg_rgb, np.ones((SRC, SRC), np.float32),
                   np.ones((SRC, SRC), bool), z_bg / f, BG_K, THIN, rng, 0.5, 0.2))
print(f"  层A 内容背景   {SRC*SRC:>9,} 泼溅")

# ---------- 层 B：内容区前景（公告板）----------
fg_sel = fg_soft > 0.02
P = backproject(z, SRC)
layers.append(pack(P, billboard_normals(P), rgb, fg_soft, fg_sel,
                   z / f, FG_K, THIN, rng, 0.3, 0.15))
print(f"  层B 内容前景   {int(fg_sel.sum()):>9,} 泼溅")

# ---------- 层 C：反射填充环（半分辨率）----------
HS = SRC // 2
PH = PAD // 2
CS = HS + 2 * PH                                    # 半分辨率画布
rgb_pad = cv2.copyMakeBorder(bg_rgb, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101)
z_pad = cv2.copyMakeBorder(z_bg, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101)
rgb_h = cv2.resize(rgb_pad, (CS, CS), interpolation=cv2.INTER_AREA)
z_h = cv2.resize(z_pad, (CS, CS), interpolation=cv2.INTER_AREA)
ring = np.ones((CS, CS), bool)
ring[PH:PH + HS, PH:PH + HS] = False                # 去掉中央内容区
# 半分辨率像素 u_h -> 全分辨率填充画布 U = 2*u_h -> 内容区坐标 = U - PAD
P = backproject(z_h, CS, px=2.0, off=PAD)
z_h_n = cv2.GaussianBlur(z_h, (0, 0), 10)
N = normals_from(backproject(z_h_n, CS, px=2.0, off=PAD))
layers.append(pack(P, N, rgb_h, np.ones((CS, CS), np.float32), ring,
                   2.0 * z_h / f, BG_K, THIN * 2.0, rng, 0.5, 0.2))
print(f"  层C 填充环     {int(ring.sum()):>9,} 泼溅")

rec = np.concatenate(layers)
rec.tofile(OUT)
print(f"共 {len(rec):,} 泼溅  ->  {OUT}  {os.path.getsize(OUT)/1e6:.1f} MB")

# ---------- 层D：能量层（单独文件，场景里绕 Z 轴旋转）----------
if ENERGY:
    e_sel = energy > 0
    Pe = backproject(z_bg, SRC)
    Ne = normals_from(backproject(cv2.GaussianBlur(z_bg, (0, 0), 20), SRC))
    flow = pack(Pe, Ne, rgb, np.ones((SRC, SRC), np.float32), e_sel,
                z_bg / f, BG_K, THIN, rng, 0.5, 0.2)
    flow.tofile(FLOW_OUT)
    print(f"能量层 {len(flow):,} 泼溅  ->  {FLOW_OUT}  {os.path.getsize(FLOW_OUT)/1e6:.1f} MB")

# ---------- 层E：漩涡层（单独文件），并拟合它所在平面供场景求旋转轴 ----------
if VORTEX:
    v_sel = vortex_soft > 0.02
    Pv = backproject(z_bg, SRC)
    Nv = normals_from(backproject(cv2.GaussianBlur(z_bg, (0, 0), 20), SRC))
    # 漩涡层会整体旋转：规则泼溅网格转起来会与屏幕网格拍频出条纹，
    # 所以抖动加大到 ±1.0 像素足迹、尺度放大到 1.4x
    vortex = pack(Pv, Nv, rgb, vortex_soft, v_sel,
                  z_bg / f, BG_K * 1.4, THIN, rng, 1.0, 0.3)
    vortex.tofile(VORTEX_OUT)
    P3 = vortex["pos"].astype(np.float64)
    c = P3.mean(0)
    # 最小二乘拟合平面 n·(p-c)=0
    _, _, vt = np.linalg.svd(P3 - c, full_matrices=False)
    n = vt[2]
    if n[2] > 0:
        n = -n                      # 法线朝向相机（相机在原点，场景在 -Z）
    r = np.linalg.norm(P3 - c, axis=1)
    print(f"漩涡层 {len(vortex):,} 泼溅 -> {VORTEX_OUT}")
    print(f"  平面中心 {c.round(4)}  法线 {n.round(4)}  半径 p95 {np.percentile(r,95):.3f}")
    import json
    json.dump({"center": c.round(5).tolist(), "normal": n.round(5).tolist(),
               "radius": float(np.percentile(r, 95))},
              open("assets/vortex_plane.json", "w"))

pos = rec["pos"]
print("bbox min", pos.min(0).round(3), "max", pos.max(0).round(3))
