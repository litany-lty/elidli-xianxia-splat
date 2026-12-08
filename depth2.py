"""升级版深度估计：Depth Anything V2 Base/Large（Small -> Base/Large），支持更高推理分辨率。"""
import torch, numpy as np, cv2, time, sys
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

MID = sys.argv[1] if len(sys.argv) > 1 else "depth-anything/Depth-Anything-V2-Base-hf"
INFER = int(sys.argv[2]) if len(sys.argv) > 2 else 518

t0 = time.time()
print(f"loading {MID}  infer_size={INFER}", flush=True)
proc = AutoImageProcessor.from_pretrained(MID)
model = AutoModelForDepthEstimation.from_pretrained(MID).eval()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)

img = Image.open(os.environ.get("SRC_IMG", "xianxia-casting-spell.jpg")).convert("RGB")
inputs = proc(images=img, return_tensors="pt", size={"height": INFER, "width": INFER})
with torch.no_grad():
    pred = model(**inputs).predicted_depth
print("pred", tuple(pred.shape), float(pred.min()), float(pred.max()), flush=True)

d = pred.squeeze().cpu().numpy().astype(np.float32)
d = cv2.resize(d, img.size, interpolation=cv2.INTER_CUBIC)
np.save("assets/depth_v2.npy", d)
cv2.imwrite("assets/depth_v2.png", (255*(d-d.min())/(d.max()-d.min()+1e-9)).astype(np.uint8))
print(f"saved assets/depth_v2.npy  total {time.time()-t0:.1f}s", flush=True)
