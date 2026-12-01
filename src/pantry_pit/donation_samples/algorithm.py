from .contracts import DonationSamples
from hashlib import sha256
import json


def _row_key(row: dict) -> tuple[int, str]:
    return (row["day"], row["id"])


def _is_matured_positive(row: dict) -> bool:
    return row["label"] == 1 and row["label_day"] is not None


def _validation_centers_without_positive(
    train_rows: list[dict], eval_rows: list[dict]
) -> list[str]:
    # 参评仓是切片中出现过的全部配餐中心。某仓在留出集里没有成熟正例时，
    # 评估样本在该仓上只剩负例或完全缺样，分布失真，暂缓签发。
    participating = {row["center"] for row in train_rows + eval_rows}
    positive = {row["center"] for row in eval_rows if _is_matured_positive(row)}
    return sorted(participating - positive)


def calculate(request: DonationSamples) -> dict:
    # 排序后统一输出，保证同一份单据换序重跑时样本归属与摘要一致。
    train_rows = sorted(request.train_rows, key=_row_key)
    eval_rows = sorted(request.eval_rows, key=_row_key)
    embargo_rows = request.embargo_rows
    missing_snapshot = request.missing_snapshot
    unmatured = request.unmatured
    train_lots = {row["lot"] for row in train_rows}
    eval_lots = {row["lot"] for row in eval_rows}
    leaked_lots = sorted(train_lots & eval_lots)
    starved_centers = _validation_centers_without_positive(train_rows, eval_rows)
    partition_empty = not (train_rows and eval_rows)
    authorized = not partition_empty and not leaked_lots and not starved_centers
    quarantine = [{"id": item, "reason": "split-embargo"} for item in embargo_rows]
    quarantine += [
        {"id": item, "reason": "missing-feature"} for item in missing_snapshot
    ]
    quarantine += [{"id": row["id"], "reason": "unmatured-label"} for row in unmatured]
    snapshot = {"training": train_rows, "validation": eval_rows}
    checksum = (
        sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
        if authorized
        else None
    )
    if authorized:
        reason = "train-and-validation-present"
    elif partition_empty:
        reason = "partition-empty"
    elif leaked_lots:
        reason = "lot-overlap-between-partitions"
    else:
        reason = "validation-center-without-matured-positive"
    return {
        "decision": "sign-snapshot" if authorized else "hold-snapshot",
        "reason": reason,
        "handoff": snapshot
        | {
            "checksum": checksum,
            "quarantine": sorted(quarantine, key=lambda x: x["id"]),
            "training_count": len(train_rows),
            "validation_count": len(eval_rows),
            "leaked_lots": leaked_lots,
            "validation_centers_without_positive": starved_centers,
        },
    }


def make_donation_samples_receipt(request: DonationSamples, output: dict) -> dict:
    train_lots = {row["lot"] for row in request.train_rows}
    eval_lots = {row["lot"] for row in request.eval_rows}
    starved = _validation_centers_without_positive(
        request.train_rows, request.eval_rows
    )
    expected = bool(
        request.train_rows
        and request.eval_rows
        and not (train_lots & eval_lots)
        and not starved
    )
    if not ((output["decision"] == "sign-snapshot") == expected):
        raise ValueError("donation_samples 结果无法与业务输入对账")
    return {
        "isolated": len(output["handoff"]["quarantine"]),
        "snapshot_checksum": output["handoff"]["checksum"],
        "held_feature_count": len(request.missing_snapshot),
        "unsettled_label_count": len(request.unmatured),
        "embargo_reason_count": len(request.embargo_rows),
        "coverage_by_distribution_center": sorted(
            {e["center"] for e in request.train_rows + request.eval_rows}
        ),
        "training_validation_lot_intersection": sorted(train_lots & eval_lots),
        "validation_centers_without_positive": starved,
    }
