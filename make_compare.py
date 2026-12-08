"""生成 v1（低密度）vs v2（高密度+后期）同区域对比图。"""
import cv2, numpy as np, sys

def crop(p, box, size=760):
    im = cv2.imread(p)
    x, y, w, h = box
    return cv2.resize(im[y:y+h, x:x+w], (size, size), interpolation=cv2.INTER_NEAREST)

boxes = {"face": (256, 200, 512, 512), "rune": (60, 60, 512, 512), "cloud": (0, 512, 512, 512)}
rows = []
for name, b in boxes.items():
    a = crop("q/cur_full.png", b); c = crop("q/final_1024.png", b)
    rows.append(np.hstack([a, c]))
cv2.imwrite("q/compare_v1_v2.png", np.vstack(rows))
print("wrote q/compare_v1_v2.png", np.vstack(rows).shape)
