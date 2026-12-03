import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _f1_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated dataset and check TT threshold baseline.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--tt-threshold", type=float, default=0.50, help="Malicious threshold on Total Trust (TT < th).")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = pd.read_csv(data_dir / "interactions.csv")
    nodes = pd.read_csv(data_dir / "nodes.csv")

    print(f"Interactions shape: {df.shape}")
    print(f"Nodes shape:        {nodes.shape}")
    assert not df.isna().any().any(), "Found NaNs in interactions.csv!"
    assert not nodes.isna().any().any(), "Found NaNs in nodes.csv!"

    for col in ["timeliness", "frequency", "experience", "message_quality", "rating", "dt", "it", "tt"]:
        cmin, cmax = float(df[col].min()), float(df[col].max())
        assert 0.0 <= cmin and cmax <= 1.0, f"Column {col} out of [0, 1]: [{cmin}, {cmax}]"

    print("\n--- Breakdown by Attack Type (Interaction Level) ---")
    grp = df.groupby("attack_type").agg(
        rows=("is_malicious", "count"),
        attack_rate=("is_attacking", "mean"),
        mean_quality=("message_quality", "mean"),
        mean_timeliness=("timeliness", "mean"),
        mean_dt=("dt", "mean"),
        mean_it=("it", "mean"),
        mean_tt=("tt", "mean"),
    )
    print(grp.round(4).to_string())

    print(f"\n--- Fixed Threshold Baseline (predict malicious if TT < {args.tt_threshold}) ---")
    y_true = df["is_malicious"].to_numpy()
    y_pred = (df["tt"].to_numpy() < args.tt_threshold).astype(int)
    overall = _f1_stats(y_true, y_pred)
    print(
        f"Overall interaction-level: P={overall['precision']:.3f} "
        f"R={overall['recall']:.3f} F1={overall['f1']:.3f}"
    )

    # Recall by attack type (shows where fixed TT threshold struggles)
    for atk, sub in df[df["is_malicious"] == 1].groupby("attack_type"):
        rec = float((sub["tt"] < args.tt_threshold).mean())
        print(f"  Recall on {atk:<14s}: {rec:.3f} (mean TT={sub['tt'].mean():.3f})")

    # Node-level aggregated mean TT check
    node_agg = df.groupby(["run_id", "provider_id"]).agg(
        is_malicious=("is_malicious", "first"),
        mean_tt=("tt", "mean"),
        last_tt=("tt", "last"),
    )
    node_stats = _f1_stats(
        node_agg["is_malicious"].to_numpy(),
        (node_agg["last_tt"].to_numpy() < args.tt_threshold).astype(int),
    )
    print(
        f"Node-level (last TT < {args.tt_threshold}): P={node_stats['precision']:.3f} "
        f"R={node_stats['recall']:.3f} F1={node_stats['f1']:.3f}"
    )
    print("\nValidation passed!")


if __name__ == "__main__":
    main()
