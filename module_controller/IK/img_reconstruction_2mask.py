# -*- coding: utf-8 -*-
"""
train_center_to_leftright.py

Left(赤)・Right(青)マスク欠損を、(Centerの1ch + 現在電圧) から補完するネットの訓練。

入力:
  - cam_mask_1ch: (1,H,W) = [center]
  - q_map:        (3,H,W) = [L,C,R] 電圧をH×Wに敷き詰めたもの（0-1 or zscore）
  合計: 4ch

出力:
  - left_hat:  (1,H,W)  ※ Left専用ネットが推定
  - right_hat: (1,H,W)  ※ Right専用ネットが推定

モデル構造:
  - LeftNet / RightNet を完全に独立した2つのUNetとして定義
  - エンコーダ・デコーダ・ヘッド全て別個のパラメータ

学習:
  - BCEWithLogits + Dice をネット別に独立計算
  - 追加で overlap penalty（任意、生成left/rightがcenterに食い込むのを抑制）

ログ:
  - train/val loss CSV（total / left / right 別）
  - loss_curve.png（3パネル）
  - 固定サンプルの GT vs Pred（3ch合成の可視化も）
"""

import csv
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm


# =========================
# Dataset
# =========================

class CenterToLeftRightDataset(Dataset):
    def __init__(
        self,
        beammask3ch_dir,
        csv_path,
        col_L="L1_V",
        col_C="C1_V",
        col_R="R1_V",
        voltage_mode="scale01",
        mask_suffix="_beam3ch.npy"
    ):
        self.beammask3ch_dir = Path(beammask3ch_dir)
        self.csv_path = Path(csv_path)

        self.col_L = col_L
        self.col_C = col_C
        self.col_R = col_R
        self.voltage_mode = voltage_mode
        self.mask_suffix = mask_suffix

        self.samples = []
        volts_list = []

        with open(self.csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = row["filename"]
                stem = Path(fname).stem

                npy_path = self.beammask3ch_dir / f"{stem}{self.mask_suffix}"
                if not npy_path.exists():
                    continue

                vL = float(row[self.col_L])
                vC = float(row[self.col_C])
                vR = float(row[self.col_R])

                self.samples.append({
                    "npy_path": npy_path,
                    "v": (vL, vC, vR),
                    "stem": stem,
                })
                volts_list.append([vL, vC, vR])

        if len(self.samples) == 0:
            raise RuntimeError("有効サンプル0です。beammask3ch_dir/csv/列名/サフィックスを確認して。")

        tmp = np.load(self.samples[0]["npy_path"])
        if tmp.ndim != 3 or tmp.shape[0] != 3:
            raise RuntimeError(f"想定外mask形状: {tmp.shape} (期待: (3,H,W))")
        self.C, self.H, self.W = tmp.shape

        volts_arr = np.array(volts_list, dtype=np.float32)
        self.v_mean = volts_arr.mean(axis=0)
        self.v_std  = volts_arr.std(axis=0) + 1e-6

        print(f"[INFO] voltage mean={self.v_mean}, std={self.v_std}")
        print(f"[INFO] mask shape=(3,{self.H},{self.W}) total={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def _make_qmap(self, v_raw):
        v = np.array(v_raw, dtype=np.float32)
        if self.voltage_mode == "scale01":
            v = v / 5.0
        elif self.voltage_mode == "zscore":
            v = (v - self.v_mean) / self.v_std
        else:
            raise ValueError(f"unknown voltage_mode: {self.voltage_mode}")

        q = np.zeros((3, self.H, self.W), dtype=np.float32)
        q[0, :, :] = v[0]
        q[1, :, :] = v[1]
        q[2, :, :] = v[2]
        return q

    def __getitem__(self, idx):
        s = self.samples[idx]

        mask3 = np.load(s["npy_path"]).astype(np.float32)
        mask3 = np.clip(mask3, 0.0, 1.0)

        left_gt   = mask3[0:1]  # (1,H,W)  GT left
        right_gt  = mask3[2:3]  # (1,H,W)  GT right
        cam_mask1 = mask3[1:2]  # (1,H,W)  center（入力）

        q_map = self._make_qmap(s["v"])  # (3,H,W)

        x4 = np.concatenate([cam_mask1, q_map], axis=0)  # (4,H,W)

        return (
            torch.from_numpy(x4),        # (4,H,W)
            torch.from_numpy(left_gt),   # (1,H,W)
            torch.from_numpy(right_gt),  # (1,H,W)
            s["stem"]
        )


# =========================
# Model（完全独立UNet × 2）
# =========================

class SingleMaskNet(nn.Module):
    """
    Left / Right どちらか1chを推定する独立UNet。
    LeftNet と RightNet はこのクラスを別インスタンスとして生成する。
    """
    def __init__(self, in_ch=4, base=32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base*2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.mid = nn.Sequential(
            nn.Conv2d(base*2, base*4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base*4, base*4, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(base*4 + base*2, base*2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(base*2 + base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Conv2d(base, 1, 1)  # 1ch logits

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        m  = self.mid(p2)

        u2 = F.interpolate(m,  size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return self.head(d1)  # (B,1,H,W)


# =========================
# Loss: BCE + Dice + overlap(optional)
# =========================

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_w=1.0, dice_w=1.0, overlap_w=0.0):
        super().__init__()
        self.bce_w = bce_w
        self.dice_w = dice_w
        self.overlap_w = overlap_w

    def forward(self, logits, gt, cam_mask1=None):
        """
        logits:    (B,1,H,W)
        gt:        (B,1,H,W)
        cam_mask1: (B,1,H,W) ※ overlap penaltyに使う（任意）
        """
        bce = F.binary_cross_entropy_with_logits(logits, gt)

        probs   = torch.sigmoid(logits)
        probs_f = probs.view(probs.size(0), -1)
        gt_f    = gt.view(gt.size(0), -1)
        inter   = (probs_f * gt_f).sum(dim=1)
        union   = probs_f.sum(dim=1) + gt_f.sum(dim=1) + 1e-6
        dice    = (1.0 - 2.0 * inter / union).mean()

        loss = self.bce_w * bce + self.dice_w * dice

        if (self.overlap_w > 0.0) and (cam_mask1 is not None):
            overlap = (probs * cam_mask1).mean()
            loss = loss + self.overlap_w * overlap

        return loss


# =========================
# Utils（ログ・可視化）
# =========================

def save_loss_curve(log_dir, epochs,
                    train_losses,   val_losses,
                    train_losses_L, val_losses_L,
                    train_losses_R, val_losses_R):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, tr, vl, title in zip(
        axes,
        [train_losses,   train_losses_L,   train_losses_R],
        [val_losses,     val_losses_L,     val_losses_R],
        ["Total Loss",   "Left Loss",      "Right Loss"],
    ):
        ax.plot(epochs, tr, label="train")
        ax.plot(epochs, vl, label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    out_path = log_dir / "loss_curve.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[LOG] loss curve saved: {out_path}")


def save_loss_csv(log_dir, epochs,
                  train_losses,   val_losses,
                  train_losses_L, val_losses_L,
                  train_losses_R, val_losses_R):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "loss_log.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch",
                    "train_loss",        "val_loss",
                    "train_loss_left",   "val_loss_left",
                    "train_loss_right",  "val_loss_right"])
        for row in zip(epochs,
                       train_losses,   val_losses,
                       train_losses_L, val_losses_L,
                       train_losses_R, val_losses_R):
            w.writerow(row)
    print(f"[LOG] loss csv saved: {csv_path}")


def save_debug_samples(net_L, net_R, dataset, indices, out_dir, device="cuda", epoch=None):
    """
    GT 3ch と Pred 3ch（left/rightは予測、centerは入力のまま）を横並び保存。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_L.eval()
    net_R.eval()

    with torch.no_grad():
        for i, idx in enumerate(indices):
            x4, left_gt, right_gt, stem = dataset[idx]
            x4b = x4.unsqueeze(0).to(device)  # (1,4,H,W)

            left_prob  = torch.sigmoid(net_L(x4b))[0, 0].cpu().numpy()
            right_prob = torch.sigmoid(net_R(x4b))[0, 0].cpu().numpy()
            left_bin  = (left_prob  > 0.5).astype(np.uint8)
            right_bin = (right_prob > 0.5).astype(np.uint8)

            center_bin_in = (x4.numpy()[0]       > 0.5).astype(np.uint8)
            gt_left_bin   = (left_gt.numpy()[0]  > 0.5).astype(np.uint8)
            gt_right_bin  = (right_gt.numpy()[0] > 0.5).astype(np.uint8)

            H, W = gt_left_bin.shape

            # GT 3ch可視化（BGR）
            gt_vis = np.zeros((H, W, 3), dtype=np.uint8)
            gt_vis[gt_left_bin.astype(bool)]   = (0, 0, 255)   # left:   red
            gt_vis[center_bin_in.astype(bool)] = (0, 255, 0)   # center: green
            gt_vis[gt_right_bin.astype(bool)]  = (255, 0, 0)   # right:  blue

            # Pred 3ch可視化（left/rightは予測、centerは入力のまま）
            pred_vis = np.zeros((H, W, 3), dtype=np.uint8)
            pred_vis[left_bin.astype(bool)]     = (0, 0, 255)
            pred_vis[center_bin_in.astype(bool)]= (0, 255, 0)
            pred_vis[right_bin.astype(bool)]    = (255, 0, 0)

            concat   = np.concatenate([gt_vis, pred_vis], axis=1)
            out_name = (f"epoch{epoch:03d}_gen_{i:02d}_{stem}.png"
                        if epoch is not None else f"gen_{i:02d}_{stem}.png")
            cv2.imwrite(str(out_dir / out_name), concat)
            print(f"[LOG] debug sample saved: {out_dir / out_name}")


# =========================
# Train loop
# =========================

def train_center_to_leftright(
    beammask3ch_dir,
    csv_path,
    col_L="L1_V",
    col_C="C1_V",
    col_R="R1_V",
    voltage_mode="scale01",
    batch_size=32,
    num_epochs=300,
    lr=1e-3,
    val_ratio=0.1,
    device="cuda",
    save_interval=50,
    log_subdir="training_logs_center_to_leftright",
    bce_w=1.0,
    dice_w=1.0,
    overlap_w=0.0,
):
    full_ds = CenterToLeftRightDataset(
        beammask3ch_dir=beammask3ch_dir,
        csv_path=csv_path,
        col_L=col_L, col_C=col_C, col_R=col_R,
        voltage_mode=voltage_mode,
        mask_suffix="_beam3ch.npy",
    )

    n_total = len(full_ds)
    n_val   = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])
    print(f"[INFO] n_train={n_train}, n_val={n_val}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    # 完全独立した2つのネット
    net_L = SingleMaskNet(in_ch=4, base=32).to(device)
    net_R = SingleMaskNet(in_ch=4, base=32).to(device)

    opt_L = torch.optim.Adam(net_L.parameters(), lr=lr)
    opt_R = torch.optim.Adam(net_R.parameters(), lr=lr)

    criterion = BCEDiceLoss(bce_w=bce_w, dice_w=dice_w, overlap_w=overlap_w)

    beammask3ch_dir = Path(beammask3ch_dir)
    log_dir = beammask3ch_dir / log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(0)
    num_gen_samples = min(5, len(full_ds))
    fixed_indices   = np.random.choice(len(full_ds), size=num_gen_samples, replace=False)
    print(f"[INFO] fixed sample indices: {fixed_indices}")

    epochs_log     = []
    train_losses,   val_losses   = [], []
    train_losses_L, val_losses_L = [], []
    train_losses_R, val_losses_R = [], []
    best_val = float("inf")

    for epoch in range(1, num_epochs + 1):
        # ---- train ----
        net_L.train()
        net_R.train()
        train_sum, train_sum_L, train_sum_R = 0.0, 0.0, 0.0

        for x4, left_gt, right_gt, _ in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x4       = x4.to(device)       # (B,4,H,W)
            left_gt  = left_gt.to(device)  # (B,1,H,W)
            right_gt = right_gt.to(device) # (B,1,H,W)
            cam_mask1 = x4[:, 0:1]         # (B,1,H,W) center

            # --- Left Net ---
            opt_L.zero_grad()
            loss_L = criterion(net_L(x4), left_gt, cam_mask1=cam_mask1)
            loss_L.backward()
            opt_L.step()

            # --- Right Net ---
            opt_R.zero_grad()
            loss_R = criterion(net_R(x4), right_gt, cam_mask1=cam_mask1)
            loss_R.backward()
            opt_R.step()

            b = x4.size(0)
            train_sum_L += loss_L.item() * b
            train_sum_R += loss_R.item() * b
            train_sum   += (loss_L.item() + loss_R.item()) / 2.0 * b

        train_loss   = train_sum   / n_train
        train_loss_L = train_sum_L / n_train
        train_loss_R = train_sum_R / n_train

        # ---- val ----
        net_L.eval()
        net_R.eval()
        val_sum, val_sum_L, val_sum_R = 0.0, 0.0, 0.0
        with torch.no_grad():
            for x4, left_gt, right_gt, _ in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                x4       = x4.to(device)
                left_gt  = left_gt.to(device)
                right_gt = right_gt.to(device)
                cam_mask1 = x4[:, 0:1]

                loss_L = criterion(net_L(x4), left_gt,  cam_mask1=cam_mask1)
                loss_R = criterion(net_R(x4), right_gt, cam_mask1=cam_mask1)

                b = x4.size(0)
                val_sum_L += loss_L.item() * b
                val_sum_R += loss_R.item() * b
                val_sum   += (loss_L.item() + loss_R.item()) / 2.0 * b

        val_loss   = val_sum   / n_val
        val_loss_L = val_sum_L / n_val
        val_loss_R = val_sum_R / n_val

        epochs_log.append(epoch)
        train_losses.append(train_loss);     val_losses.append(val_loss)
        train_losses_L.append(train_loss_L); val_losses_L.append(val_loss_L)
        train_losses_R.append(train_loss_R); val_losses_R.append(val_loss_R)

        print(f"Epoch {epoch:03d} | "
              f"train={train_loss:.6f} (L={train_loss_L:.6f} R={train_loss_R:.6f}) | "
              f"val={val_loss:.6f} (L={val_loss_L:.6f} R={val_loss_R:.6f})")

        # best（total val lossで管理）
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": net_L.state_dict()},
                       log_dir / "net_L_best.pth")
            torch.save({"model_state_dict": net_R.state_dict()},
                       log_dir / "net_R_best.pth")
            print(f"  -> best updated (val={val_loss:.6f})")

        save_loss_csv(
            log_dir, epochs_log,
            train_losses,   val_losses,
            train_losses_L, val_losses_L,
            train_losses_R, val_losses_R,
        )

        if (epoch % save_interval == 0) or (epoch == num_epochs):
            torch.save({"model_state_dict": net_L.state_dict()},
                       log_dir / f"net_L_epoch{epoch:03d}.pth")
            torch.save({"model_state_dict": net_R.state_dict()},
                       log_dir / f"net_R_epoch{epoch:03d}.pth")
            print(f"[LOG] checkpoint saved: epoch{epoch:03d}")

            save_loss_curve(
                log_dir, epochs_log,
                train_losses,   val_losses,
                train_losses_L, val_losses_L,
                train_losses_R, val_losses_R,
            )

            gen_dir = log_dir / f"gen_epoch{epoch:03d}"
            save_debug_samples(net_L, net_R, full_ds, fixed_indices,
                               gen_dir, device=device, epoch=epoch)

    return net_L, net_R, log_dir


# =========================
# main
# =========================

if __name__ == "__main__":
    # ★あなたの環境に合わせてここだけ変える★

    BEAM3CH_DIR = r"C:/Users/ishiz/Documents/Akamine_workspace/master_thesis_2025/SMR_control_3D/module_controller/IK/1module_babbling_data/normal/roi_aug_shift5_rot30_beammask_3ch"
    CSV_PATH    = r"C:/Users/ishiz/Documents/Akamine_workspace/master_thesis_2025/SMR_control_3D/module_controller/IK/1module_babbling_data/normal/aug_shift5_rot30/signals_aug.csv"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    net_L, net_R, log_dir = train_center_to_leftright(
        beammask3ch_dir=BEAM3CH_DIR,
        csv_path=CSV_PATH,
        col_L="L1_V", col_C="C1_V", col_R="R1_V",
        voltage_mode="scale01",
        batch_size=64,
        num_epochs=5000,
        lr=1e-3,
        val_ratio=0.1,
        device=device,
        save_interval=100,
        log_subdir="training_logs_center_to_leftright",
        bce_w=1.0,
        dice_w=1.0,
        overlap_w=0.0,
    )

    print(f"[INFO] training finished. logs saved in: {log_dir}")