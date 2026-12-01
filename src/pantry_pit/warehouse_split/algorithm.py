from collections import defaultdict

from .contracts import WarehouseSplit


def _crosses_split(days: list[int], split_day: int) -> bool:
    # 分界日当天归留出集，所以只有严格早于分界日的样本能进训练；
    # 同一批同时含分界日前后样本即为跨界批次。
    return min(days) < split_day <= max(days)


def calculate(request: WarehouseSplit) -> dict:
    labeled = request.labeled
    split_day = request.split_day
    window = request.window
    by_lot = defaultdict(list)
    for candidate in labeled:
        by_lot[candidate["lot"]].append(candidate)
    train, future, embargo = [], [], []
    for lot in sorted(by_lot):
        rows = sorted(by_lot[lot], key=lambda e: (e["day"], e["id"]))
        if _crosses_split([row["day"] for row in rows], split_day):
            # 整批留给训练：既避免同一捐赠批次同时进训练与验证造成泄漏，
            # 也保住批内稀少的领取正例。
            train.extend(rows)
            continue
        for row in rows:
            if row["day"] >= split_day:
                future.append(row)
            elif row["day"] + window >= split_day:
                embargo.append(row)
            else:
                train.append(row)
    train.sort(key=lambda e: (e["day"], e["id"]))
    future.sort(key=lambda e: (e["day"], e["id"]))
    embargo.sort(key=lambda e: (e["day"], e["id"]))
    return {
        "train_rows": train,
        "eval_rows": future,
        "embargo_rows": [row["id"] for row in embargo],
    }


def make_warehouse_split_receipt(request: WarehouseSplit, output: dict) -> dict:
    if not (
        len(output["train_rows"])
        + len(output["eval_rows"])
        + len(output["embargo_rows"])
        == len(request.labeled)
    ):
        raise ValueError("warehouse_split 结果无法与业务输入对账")
    training_lots = {row["lot"] for row in output["train_rows"]}
    validation_lots = {row["lot"] for row in output["eval_rows"]}
    return {
        "training": len(output["train_rows"]),
        "holdout": len(output["eval_rows"]),
        "split_cutoff_day": request.split_day,
        "training_latest_day": max(
            (r["day"] for r in output["train_rows"]), default=None
        ),
        "validating_earliest_day": min(
            (r["day"] for r in output["eval_rows"]), default=None
        ),
        "observed_positives_in_training": sum(
            row["label"] for row in output["train_rows"]
        ),
        "observed_positives_in_validation": sum(
            row["label"] for row in output["eval_rows"]
        ),
        "crossing_labels": output["embargo_rows"],
        "training_lots": sorted(training_lots),
        "validation_lots": sorted(validation_lots),
        "training_validation_lot_intersection": sorted(
            training_lots & validation_lots
        ),
    }
