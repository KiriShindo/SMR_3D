# -*- coding: utf-8 -*-
"""
grouped_bar_chart.py

グループ化棒グラフ生成スクリプト（統合版）

前のコードの設定を完全に引き継ぎ：
- フォント: Times New Roman
- 軸ラベル: 18pt
- 目盛値: 16pt
- 凡例: 12pt
- 図サイズ: 7 × 4.5
- 保存DPI: 300

使い方：
1. 下記の DATA に数値を入力
2. OUT_PNG に出力パスを指定
3. このコードを実行
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# =========================================================
# ★ ここだけ編集 - 数値を入力してください
# =========================================================

# 各 #Modules に対して、以下の形式で入力：
# "モジュール名": (データ拡張なし_mean, データ拡張なし_std, データ拡張あり_mean, データ拡張あり_std)

DATA = {
    "#Modules=1": (0.51, 0.37, 0.15, 0.03),      # ← ここに数値を入力
    "#Modules=2": (0.51, 0.26, 0.12, 0.03),      # ← ここに数値を入力
    "#Modules=3": (0.55, 0.17, 0.15, 0.06),      # ← ここに数値を入力
    "#Modules=4": (0.70, 0.24, 0.21, 0.07),      # ← ここに数値を入力
    "#Modules=5": (0.78, 0.23, 0.35, 0.13),      # ← ここに数値を入力
}

# 凡例ラベル（条件名）
LABEL_NO_AUG = "w/o Augmentation"
LABEL_WITH_AUG = "w/ Augmentation"

# 出力PNG
OUT_PNG = str(_PROJECT_ROOT / "IK_only_result_0307_noaug/final_mse_comp.png")

# =========================================================
# ★ 以下は編集不要 - 自動実行されます
# =========================================================

plt.rcParams["font.family"] = "Times New Roman"


def validate_data(data_dict):
    """データ形式をチェック"""
    if not isinstance(data_dict, dict):
        raise TypeError("DATA は辞書型である必要があります")
    
    if len(data_dict) == 0:
        raise ValueError("DATA が空です")
    
    for key, value in data_dict.items():
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError(
                f"'{key}' の値が不正です。"
                f"(no_aug_mean, no_aug_std, with_aug_mean, with_aug_std) の4つの値が必要です"
            )
        
        for i, v in enumerate(value):
            if not isinstance(v, (int, float)):
                raise TypeError(
                    f"'{key}' の {i} 番目の値が数値ではありません: {v}"
                )


def generate_grouped_bar_chart(data_dict, label_no_aug, label_with_aug, out_path):
    """グループ化棒グラフを生成"""
    
    # データ抽出
    modules = list(data_dict.keys())
    no_aug_means = []
    no_aug_stds = []
    with_aug_means = []
    with_aug_stds = []
    
    for key in modules:
        no_aug_m, no_aug_s, with_aug_m, with_aug_s = data_dict[key]
        no_aug_means.append(no_aug_m)
        no_aug_stds.append(no_aug_s)
        with_aug_means.append(with_aug_m)
        with_aug_stds.append(with_aug_s)
    
    no_aug_means = np.array(no_aug_means, dtype=np.float32)
    no_aug_stds = np.array(no_aug_stds, dtype=np.float32)
    with_aug_means = np.array(with_aug_means, dtype=np.float32)
    with_aug_stds = np.array(with_aug_stds, dtype=np.float32)
    
    # ===== グラフ作成 =====
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    n_groups = len(modules)
    x = np.arange(n_groups)
    bar_width = 0.35
    
    # ===== 棒グラフ描画 =====
    bars1 = ax.bar(
        x - bar_width / 2,
        no_aug_means,
        bar_width,
        label=label_no_aug,
        yerr=no_aug_stds,
        capsize=5,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
        alpha=0.8,
    )
    
    bars2 = ax.bar(
        x + bar_width / 2,
        with_aug_means,
        bar_width,
        label=label_with_aug,
        yerr=with_aug_stds,
        capsize=5,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
        alpha=0.8,
    )
    
    # ===== 軸ラベルと目盛フォントサイズ調整 =====
    ax.set_ylabel("Normalized MSE at Final Step", fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels(modules, fontsize=16, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=16)
    
    # ===== グリッド =====
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    
    # ===== y軸下限を0に =====
    ax.set_ylim(bottom=0.0)
    
    # ===== 凡例：前のコードの設定を完全に引き継ぎ =====
    ax.legend(
        fontsize=12,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
    )
    
    # ===== レイアウト調整 =====
    plt.tight_layout()
    
    # ===== 保存 =====
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"[OK] グラフを保存しました -> {out_path}")


def main():
    print("=" * 70)
    print("グループ化棒グラフ生成スクリプト")
    print("=" * 70)
    
    # データ検証
    try:
        validate_data(DATA)
    except (TypeError, ValueError) as e:
        print(f"[ERROR] データ検証失敗: {e}")
        return
    
    # グラフ生成
    try:
        generate_grouped_bar_chart(DATA, LABEL_NO_AUG, LABEL_WITH_AUG, OUT_PNG)
        print("[SUCCESS] 完了")
    except Exception as e:
        print(f"[ERROR] グラフ生成失敗: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()