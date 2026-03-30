import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import os

OUT_DIR = "images"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------
# 1) performance_curve.png
# -------------------------------
experiments = ["exp01","exp02","exp03","exp07","exp10","exp11","exp13","exp20"]
scores = [2.1468, 0.6877, 0.4780, 0.2210, 0.0442, 0.0221, 0.0271, 0.0289]

plt.figure(figsize=(12, 6))
plt.plot(experiments, scores, marker="o", linewidth=2)
plt.yscale("log")
plt.xlabel("Experiment")
plt.ylabel("DACON LogLoss (log scale)")
plt.title("Experiment Progression")
for x, y in zip(experiments, scores):
    plt.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "performance_curve.png"), dpi=200, bbox_inches="tight")
plt.close()

# -------------------------------
# 2) model_overview.png
# -------------------------------
W, H = 1600, 900
img = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(img)

try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
    font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    font_box = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
except:
    font_title = ImageFont.load_default()
    font_sub = ImageFont.load_default()
    font_box = ImageFont.load_default()
    font_small = ImageFont.load_default()

draw.text((60, 40), "Model Overview", fill="black", font=font_title)
draw.text((60, 100), "Dual-branch multi-view architecture for structural stability prediction", fill="black", font=font_sub)

def rounded_box(x1, y1, x2, y2, text, subtext=None):
    draw.rounded_rectangle((x1, y1, x2, y2), radius=22, outline="black", width=3, fill=(245,245,245))
    bbox = draw.textbbox((0,0), text, font=font_box)
    tw = bbox[2]-bbox[0]
    th = bbox[3]-bbox[1]
    tx = x1 + (x2-x1-tw)/2
    ty = y1 + 22
    draw.text((tx, ty), text, fill="black", font=font_box)
    if subtext:
        bbox2 = draw.multiline_textbbox((0,0), subtext, font=font_small, spacing=4)
        sw = bbox2[2]-bbox2[0]
        sx = x1 + (x2-x1-sw)/2
        sy = ty + th + 18
        draw.multiline_text((sx, sy), subtext, fill="black", font=font_small, spacing=4, align="center")

def arrow(x1, y1, x2, y2):
    draw.line((x1, y1, x2, y2), fill="black", width=4)
    import math
    ang = math.atan2(y2-y1, x2-x1)
    L = 18
    a1 = ang + math.pi*0.85
    a2 = ang - math.pi*0.85
    p1 = (x2 + L*math.cos(a1), y2 + L*math.sin(a1))
    p2 = (x2 + L*math.cos(a2), y2 + L*math.sin(a2))
    draw.polygon([(x2,y2), p1, p2], fill="black")

rounded_box(80, 220, 360, 370, "Front Image", "front.png")
rounded_box(80, 520, 360, 670, "Top Image", "top.png")
rounded_box(470, 220, 760, 370, "ConvNeXt-Small", "Front branch encoder")
rounded_box(470, 520, 760, 670, "ConvNeXt-Small", "Top branch encoder")
rounded_box(860, 220, 1120, 370, "Feature Vector", "GeM / pooled front feature")
rounded_box(860, 520, 1120, 670, "Feature Vector", "GeM / pooled top feature")
rounded_box(1220, 340, 1500, 500, "Fusion", "concat(front, top)")
rounded_box(1220, 580, 1500, 760, "Prediction Head", "FC layers\nBCEWithLogitsLoss\nstable probability")

arrow(360, 295, 470, 295)
arrow(360, 595, 470, 595)
arrow(760, 295, 860, 295)
arrow(760, 595, 860, 595)
arrow(1120, 295, 1220, 410)
arrow(1120, 595, 1220, 430)
arrow(1360, 500, 1360, 580)

draw.text((1210, 260), "Multi-view fusion", fill="black", font=font_small)
draw.text((1225, 785), "Output: stable / unstable probability", fill="black", font=font_small)

img.save(os.path.join(OUT_DIR, "model_overview.png"))

print("Saved:")
print("-", os.path.join(OUT_DIR, "performance_curve.png"))
print("-", os.path.join(OUT_DIR, "model_overview.png"))
