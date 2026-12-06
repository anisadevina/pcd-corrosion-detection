import numpy as np
import pandas as pd


def compute_binary_metrics(pred, gt):
    # Hitung komponen matriks konfusi piksel demi piksel
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)

    tp = int(np.count_nonzero(pred_b & gt_b))
    fp = int(np.count_nonzero(pred_b & ~gt_b))
    fn = int(np.count_nonzero(~pred_b & gt_b))

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    union = tp + fp + fn
    iou = tp / float(union) if union > 0 else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "IoU": iou,
    }


def summarize_metrics(per_image_df):
    # Micro dihitung dari akumulasi total piksel TP/FP/FN, sedangkan Macro dirata-rata per gambar
    total_tp = int(per_image_df["TP"].sum())
    total_fp = int(per_image_df["FP"].sum())
    total_fn = int(per_image_df["FN"].sum())

    micro_precision = total_tp / float(total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / float(total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_union = total_tp + total_fp + total_fn
    micro_iou = total_tp / float(micro_union) if micro_union > 0 else 0.0

    return {
        "num_images": int(len(per_image_df)),
        "total_TP": total_tp,
        "total_FP": total_fp,
        "total_FN": total_fn,
        "Macro_Precision": float(per_image_df["Precision"].mean()),
        "Macro_Recall": float(per_image_df["Recall"].mean()),
        "Macro_IoU": float(per_image_df["IoU"].mean()),
        "Micro_Precision": micro_precision,
        "Micro_Recall": micro_recall,
        "Micro_IoU": micro_iou,
    }


def build_comparison_table(orig_summary, clahe_summary):
    metric_keys = [
        "Macro_Precision",
        "Macro_Recall",
        "Macro_IoU",
        "Micro_Precision",
        "Micro_Recall",
        "Micro_IoU",
        "total_TP",
        "total_FP",
        "total_FN",
    ]
    rows = []
    for k in metric_keys:
        v_orig = orig_summary[k]
        v_clahe = clahe_summary[k]
        rows.append({
            "Metric": k,
            "Original": v_orig,
            "Full_CLAHE": v_clahe,
            "Delta_CLAHE_minus_Orig": v_clahe - v_orig,
        })
    return pd.DataFrame(rows)
