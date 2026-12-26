# # import os
# # import cv2
# # import numpy as np
# # from PIL import Image

# # # ====== tint（例：片チャネルだけ残す方式）======
# # def make_red_tint(bgr):
# #     out = np.zeros_like(bgr)
# #     out[..., 2] = bgr[..., 2]  # R
# #     return out

# # def make_blue_tint(bgr):
# #     out = np.zeros_like(bgr)
# #     out[..., 0] = bgr[..., 0]  # B
# #     return out


# # def make_overlay_gif(
# #     n: int,
# #     m: int,
# #     fb_root: str,          # ...\selected_[m]
# #     target_img_path: str,  # ...\roi\[m].png
# #     save_dir: str,
# #     gif_duration: float = 1.0,
# # ):
# #     # --- target 読み込み ---
# #     img_target_roi = cv2.imread(target_img_path)
# #     if img_target_roi is None:
# #         raise FileNotFoundError(f"Target not found: {target_img_path}")

# #     frames = []

# #     # --- fb_step_01..10 を順に読む ---
# #     for i in range(1, 11):
# #         step_dir = os.path.join(fb_root, f"fb_step_{i:02d}")
# #         cam_path = os.path.join(step_dir, "roi_captured_raw.png")

# #         roi_cam = cv2.imread(cam_path)
# #         if roi_cam is None:
# #             print(f"[WARN] missing: {cam_path}")
# #             continue

# #         # サイズ合わせ
# #         if roi_cam.shape != img_target_roi.shape:
# #             roi_cam_resized = cv2.resize(roi_cam, (img_target_roi.shape[1], img_target_roi.shape[0]))
# #         else:
# #             roi_cam_resized = roi_cam

# #         # ===== 合成（暗くならない寄せ）
# #         # 1) まず赤/青を加算（addWeighted 0.5/0.5だと暗くなりがち）
# #         overlay_bgr = cv2.add(
# #             make_red_tint(roi_cam_resized),
# #             make_blue_tint(img_target_roi)
# #         )
# #         # 2) capturedの形状が分かるように少しだけ元画像を残す（任意）
# #         overlay_bgr = cv2.addWeighted(roi_cam_resized, 0.3, overlay_bgr, 1.0, 0)

# #         # ====== ここからGIF用フレーム化（あなたの方式に合わせる）=====
# #         img_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
# #         frames.append(Image.fromarray(img_rgb))

# #     if not frames:
# #         print("[GIF] No frames, skip.")
# #         return

# #     os.makedirs(save_dir, exist_ok=True)
# #     gif_path = os.path.join(save_dir, f"overlay_time_series_selected_{m}.gif")

# #     # ====== GIF保存（あなたのcreate_mse_plot_and_gifの方式そのまま）=====
# #     durations_ms = [int(gif_duration * 1000)] * len(frames)
# #     frames[0].save(
# #         gif_path,
# #         save_all=True,
# #         append_images=frames[1:],
# #         duration=durations_ms,
# #         loop=0
# #     )
# #     print(f"[GIF] saved -> {gif_path}")


# import os
# from PIL import Image

# def make_overlay_gif_fb00_10(
#     trial_dir: str,      # ...\trial_00_1
#     save_path: str,      # 出力したいGIFのフルパス
#     gif_duration: float = 1.0,  # 1フレームあたり秒
# ):
#     frames = []

#     # fb_step_00 ～ fb_step_10 を順に読む
#     for i in range(11):  # 0〜10
#         step_dir = os.path.join(trial_dir, f"fb_step_{i:02d}")
#         img_path = os.path.join(step_dir, "roi_overlay_red_orig_blue_cap.png")

#         if not os.path.isfile(img_path):
#             print(f"[WARN] missing: {img_path}")
#             continue

#         img = Image.open(img_path).convert("RGB")
#         frames.append(img)
#         print(f"[INFO] add frame i={i:02d}, path={img_path}")

#     print(f"[INFO] total frames = {len(frames)}")

#     if len(frames) < 2:
#         print("[ERROR] フレームが2枚未満なので、GIFにしても見た目が切り替わりません。")
#         return

#     # GIF保存
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)

#     frames[0].save(
#         save_path,
#         save_all=True,
#         append_images=frames[1:],
#         duration=int(gif_duration * 1000),  # 1秒
#         loop=0  # 無限ループ
#     )
#     print(f"[GIF] saved -> {save_path}")


# if __name__ == "__main__":
#     BASE_DIR = r"IK_only_result_multi_affine\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5_AFF1_ROT30_TX15_TYm25"
#     TRIAL_NAME = "trial_03_6"

#     trial_dir = os.path.join(BASE_DIR, TRIAL_NAME)
#     save_path = os.path.join(trial_dir, "trial_00_1_overlay_fb00-10.gif")

#     make_overlay_gif_fb00_10(
#         trial_dir=trial_dir,
#         save_path=save_path,
#         gif_duration=1.0,  # 1秒ごと
#     )




# import os
# from pathlib import Path
# from PIL import Image

# def make_overlay_gif_from_folder(
#     folder_path: str,    # ← フォルダ指定
#     save_path: str,
#     gif_duration: float = 1.0,
# ):
#     frames = []

#     folder = Path(folder_path)

#     # 対象拡張子
#     exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

#     # 画像一覧取得（←重要：名前順ソート）
#     image_paths = sorted(
#         [p for p in folder.iterdir() if p.suffix.lower() in exts]
#     )

#     print(f"[INFO] found {len(image_paths)} images")

#     for i, img_path in enumerate(image_paths):
#         try:
#             img = Image.open(img_path).convert("RGB")
#             frames.append(img)
#             print(f"[INFO] add frame {i+1}: {img_path.name}")
#         except Exception as e:
#             print(f"[WARN] skip {img_path}: {e}")

#     if len(frames) < 2:
#         print("[ERROR] フレームが2枚未満なのでGIFになりません")
#         return

#     os.makedirs(os.path.dirname(save_path), exist_ok=True)

#     frames[0].save(
#         save_path,
#         save_all=True,
#         append_images=frames[1:],
#         duration=int(gif_duration * 1000),
#         loop=0
#     )

#     print(f"[GIF] saved -> {save_path}")


# if __name__ == "__main__":
#     folder = r"devision_net\devnet_data_new\ini"
#     save_path = r"devision_net\devnet_data_new\ini\all.gif"

#     make_overlay_gif_from_folder(
#         folder_path=folder,
#         save_path=save_path,
#         gif_duration=1.0
#     )



import os
import random
from pathlib import Path
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[0]

def make_overlay_gif_from_folder_random(
    folder_path: str,
    save_path: str,
    gif_duration: float = 1.0,
    seed: int | None = None,   # 再現性いらなければ None
):
    frames = []

    folder = Path(folder_path)

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    # 画像一覧取得（いったんリスト化）
    image_paths = [p for p in folder.iterdir() if p.suffix.lower() in exts]
    print(f"[INFO] found {len(image_paths)} images")

    if len(image_paths) < 2:
        print("[ERROR] 画像が2枚未満なのでGIFになりません")
        return

    # ランダム順に並び替え
    if seed is not None:
        random.seed(seed)
    random.shuffle(image_paths)

    for i, img_path in enumerate(image_paths):
        try:
            img = Image.open(img_path).convert("RGB")
            frames.append(img)
            print(f"[INFO] add frame {i+1}: {img_path.name}")
        except Exception as e:
            print(f"[WARN] skip {img_path}: {e}")

    if len(frames) < 2:
        print("[ERROR] 読めたフレームが2枚未満です")
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(gif_duration * 1000),
        loop=0
    )

    print(f"[GIF] saved -> {save_path}")


if __name__ == "__main__":
    folder = str(_PROJECT_ROOT / "module_controller/IK/1module_babbling_data/normal/roi")
    save_path = os.path.join(folder, "all_random.gif")

    make_overlay_gif_from_folder_random(
        folder_path=folder,
        save_path=save_path,
        gif_duration=0.1,
        seed=None   # 例: 42 にすると毎回同じランダム順
    )




# import os
# import os
# import random
# import numpy as np
# from PIL import Image
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# def make_random_equation_gif_latex(
#     save_path: str,
#     n_frames: int = 100,
#     gif_duration: float = 0.2,
#     seed: int | None = None,
#     img_size_px=(800, 450),   # 出力画像サイズ（px）
#     font_size: int = 44,
#     dpi: int = 100,
# ):
#     if seed is not None:
#         random.seed(seed)

#     frames = []
#     W, H = img_size_px
#     figsize = (W / dpi, H / dpi)

#     # Times New Roman（環境に無ければ別フォントに置き換わる場合あり）
#     plt.rcParams["font.family"] = "Times New Roman"
#     # LaTeX本体は不要（matplotlibのmathtextでOK）
#     plt.rcParams["text.usetex"] = False

#     for _ in range(n_frames):
#         L = random.uniform(0.0, 5.0)
#         C = random.uniform(0.0, 5.0)
#         R = random.uniform(0.0, 5.0)

#         # LaTeX風（mathtext）で下付き
#         lines = [
#             rf"$V^L = {L:.2f}$",
#             rf"$V^C = {C:.2f}$",
#             rf"$V^R = {R:.2f}$",
#         ]

#         fig = plt.Figure(figsize=figsize, dpi=dpi)
#         canvas = FigureCanvas(fig)
#         ax = fig.add_axes([0, 0, 1, 1])  # 余白なし
#         ax.set_axis_off()
#         ax.set_xlim(0, 1)
#         ax.set_ylim(0, 1)

#         # 位置調整（上から3行）
#         y0 = 0.70
#         dy = 0.18
#         x = 0.10

#         for i, s in enumerate(lines):
#             ax.text(
#                 x, y0 - i * dy, s,
#                 fontsize=font_size,
#                 ha="left", va="center",
#                 color="black",
#             )

#         canvas.draw()
#         buf = np.asarray(canvas.buffer_rgba())  # (H, W, 4) RGBA
#         img = Image.fromarray(buf, mode="RGBA").convert("RGB")
#         frames.append(img)

#         plt.close(fig)

#     if len(frames) < 2:
#         print("[ERROR] frames < 2")
#         return

#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     frames[0].save(
#         save_path,
#         save_all=True,
#         append_images=frames[1:],
#         duration=int(gif_duration * 1000),
#         loop=0,
#     )
#     print(f"[GIF] saved -> {save_path}")

# if __name__ == "__main__":
#     save_path = r"~\Downloads\random_equations_latex.gif"
#     make_random_equation_gif_latex(
#         save_path=save_path,
#         n_frames=100,
#         gif_duration=0.1,
#         seed=None,  # 毎回ランダムにしたいなら None / 再現性ほしいなら整数
#         img_size_px=(900, 500),
#         font_size=52,
#         dpi=100,
#     )
