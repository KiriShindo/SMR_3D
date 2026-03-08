# luminance_single_fixedpath.py
# pip install opencv-python numpy

import cv2
import numpy as np

# ==============================
# ここだけ変更
# ==============================
IMAGE_PATH = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_dark2\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\trial_00_1\fb_step_01\roi_captured_raw.png"


def rgb_to_luma_bt709(bgr):
    # OpenCVはBGR順
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return 0.0722*b + 0.7152*g + 0.2126*r


def main():
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(IMAGE_PATH)

    y = rgb_to_luma_bt709(img)
    flat = y.reshape(-1)

    print("=== Luminance stats ===")
    print("image :", IMAGE_PATH)
    print(f"mean   : {np.mean(flat):.4f}")
    print(f"std    : {np.std(flat):.4f}")
    print(f"median : {np.median(flat):.4f}")
    print(f"min    : {np.min(flat):.4f}")
    print(f"max    : {np.max(flat):.4f}")
    print(f"p01    : {np.percentile(flat,1):.4f}")
    print(f"p05    : {np.percentile(flat,5):.4f}")
    print(f"p95    : {np.percentile(flat,95):.4f}")
    print(f"p99    : {np.percentile(flat,99):.4f}")
    print(f"rms    : {np.sqrt(np.mean(flat**2)):.4f}")


if __name__ == "__main__":
    main()
