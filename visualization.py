"""กราฟสำหรับแสดงผลใน Dashboard"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_COLORS = {"R": "#C8372D", "G": "#2E8B57", "B": "#2B6CB0"}


def plot_rgb_histogram(img: np.ndarray, title: str = ""):
    """ฮิสโตแกรมแยกช่อง R, G, B ของภาพ (รับภาพ BGR)"""
    fig, ax = plt.subplots(figsize=(5, 2.6), dpi=110)
    for i, name in ((2, "R"), (1, "G"), (0, "B")):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256]).ravel()
        ax.plot(hist, color=_COLORS[name], label=name, linewidth=1.4)
        ax.fill_between(np.arange(256), hist, color=_COLORS[name], alpha=0.12)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixels")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
