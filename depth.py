import torch, numpy as np, cv2, sys, time
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

t0=time.time()
mid = "depth-anything/Depth-Anything-V2-Small-hf"
print("loading", mid, flush=True)
proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForDepthEstimation.from_pretrained(mid).eval()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)

img = Image.open(os.environ.get("SRC_IMG", "xianxia-casting-spell.jpg")).convert("RGB")
print("input size", img.size, flush=True)
inputs = proc(images=img, return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)
pred = out.predicted_depth  # (1,H,W) relative inverse depth
print("pred shape", tuple(pred.shape), "min", float(pred.min()), "max", float(pred.max()), flush=True)

d = pred.squeeze().cpu().numpy().astype(np.float32)
d = cv2.resize(d, img.size, interpolation=cv2.INTER_CUBIC)
np.save("assets/depth_raw.npy", d)
cv2.imwrite("assets/depth_raw.png", (255*(d-d.min())/(d.max()-d.min()+1e-9)).astype(np.uint8))
print(f"depth saved, total {time.time()-t0:.1f}s", flush=True)
