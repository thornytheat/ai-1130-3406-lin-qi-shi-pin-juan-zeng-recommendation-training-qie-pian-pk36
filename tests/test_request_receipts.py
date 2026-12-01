import pytest

from pantry_pit.workflow import STAGES

from conftest import value_at


def test_service_routes_expose_every_business_contract(client):
    document = client.get("/openapi.json")
    assert document.status_code == 200
    paths = document.json()["paths"]
    assert "/api/run" in paths
    for stage in STAGES:
        assert f"/api/{stage}/inspect" in paths
        response = client.get(f"/api/{stage}/schema")
        assert response.status_code == 200
        schema = response.json()
        assert schema["stage"] == stage
        assert schema["required"]
        assert set(schema["required"]) == schema["fields"].keys()


@pytest.mark.parametrize("stage", STAGES)
def test_stage_endpoint_agrees_with_the_full_run(client, case, stage):
    inspection = client.post(f"/api/{stage}/inspect", json={})
    assert inspection.status_code == 200
    full_response = client.post("/api/run", json=case)
    assert full_response.status_code == 200
    expected = next(
        entry for entry in full_response.json()["stages"] if entry["stage"] == stage
    )
    assert inspection.json() == expected


def test_regular_case_yields_the_expected_business_decision(client):
    case_response = client.get("/api/scenarios/regular")
    assert case_response.status_code == 200
    response = client.post("/api/run", json=case_response.json()["values"])
    assert response.status_code == 200
    result = response.json()
    assert result["completed"] is True
    assert result["stage_count"] == 5
    # 批次 P-7 横跨分界日，整批留在训练侧，于是 East 在留出集中缺样；
    # 验证侧只剩 North 仓的负例。两个参评仓都没有成熟正例，暂缓签发。
    for field, expected in {
        "decision": "hold-snapshot",
        "reason": "validation-center-without-matured-positive",
        "handoff.training_count": 2,
        "handoff.validation_count": 1,
        "handoff.leaked_lots": [],
        "handoff.validation_centers_without_positive": ["East", "North"],
    }.items():
        assert value_at(result["result"], field) == expected
    assert value_at(result["result"], "handoff.checksum") is None


def test_exception_example_is_a_valid_document_with_a_distinct_decision(
    client, exception_case, case
):
    baseline = client.post("/api/run", json=case).json()["result"]
    response = client.post("/api/run", json=exception_case)
    assert response.status_code == 200
    reply = response.json()
    assert reply["completed"] is True
    assert (reply["result"]["decision"], reply["result"]["reason"]) != (
        baseline["decision"],
        baseline["reason"],
    )
    assert reply["result"]["reason"] == "partition-empty"


CROSSING_TWO_CENTER_CASE = {
    "watermark": 30,
    "window": 4,
    "split_day": 12,
    "exposures": [
        {"id": "E1", "lot": "P-7", "day": 5, "center": "East"},
        {"id": "E2", "lot": "P-7", "day": 13, "center": "East"},
        {"id": "N1", "lot": "P-8", "day": 4, "center": "North"},
        {"id": "N2", "lot": "P-9", "day": 16, "center": "North"},
        {"id": "E3", "lot": "P-11", "day": 17, "center": "East"},
    ],
    "snapshots": [
        {"lot": "P-7", "effective": 4, "known": 4, "units": 20},
        {"lot": "P-7", "effective": 12, "known": 12, "units": 2},
        {"lot": "P-8", "effective": 3, "known": 3, "units": 5},
        {"lot": "P-9", "effective": 15, "known": 15, "units": 3},
        {"lot": "P-11", "effective": 16, "known": 16, "units": 8},
    ],
    "pickups": [
        {"exposure": "E1", "day": 9},
        {"exposure": "N2", "day": 20},
        {"exposure": "E3", "day": 21},
    ],
}


def test_crossing_lot_two_center_document_signs_without_leakage(client):
    response = client.post("/api/run", json=CROSSING_TWO_CENTER_CASE)
    assert response.status_code == 200
    result = response.json()
    assert result["completed"] is True
    decision = result["result"]
    assert decision["decision"] == "sign-snapshot"
    assert decision["reason"] == "train-and-validation-present"
    assert decision["handoff"]["checksum"] is not None
    training = {row["id"]: row for row in decision["handoff"]["training"]}
    validation = {row["id"]: row for row in decision["handoff"]["validation"]}
    # 跨界批次 P-7 的两次曝光整批留在训练侧，留出集不含 P-7。
    assert {"E1", "E2"} <= training.keys()
    assert {row["lot"] for row in validation.values()}.isdisjoint({"P-7"})
    assert decision["handoff"]["leaked_lots"] == []
    # 两个参评仓在留出集里都有成熟正例。
    assert {row["center"] for row in validation.values() if row["label"] == 1} == {
        "East",
        "North",
    }
    assert decision["handoff"]["validation_centers_without_positive"] == []
    confirm = client.post(
        "/api/verify",
        json={"receipt": result, "source": CROSSING_TWO_CENTER_CASE},
    )
    assert confirm.json()["valid"] is True


def test_an_incomplete_case_returns_machine_readable_field_error(client, case):
    first = "exposures"
    del case[first]
    response = client.post("/api/run", json=case)
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "INVALID_DOCUMENT",
        "stage": None,
        "fields": [{"field": first, "kind": "missing"}],
    }


def test_stage_payload_failures_identify_the_module(client):
    name = "exposure_clock"
    response = client.post(f"/api/{name}/inspect", json={"values": {}})
    assert response.status_code == 422
    problem = response.json()["detail"]
    assert problem["stage"] == name
    assert problem["code"] == "STAGE_INPUT_REJECTED"
    assert problem["fields"]


def test_caller_can_request_a_prefix_and_validate_its_receipt(client, case):
    run = client.post(
        "/api/run", json=case, params={"stop_at": "exposure_clock"}
    ).json()
    assert run["completed"] is False
    assert run["stage_count"] == 1
    confirm = client.post("/api/verify", json={"receipt": run, "source": case})
    assert confirm.status_code == 200
    assert confirm.json()["valid"] is True
    assert confirm.json()["source_checked"] is True


def test_unknown_stage_does_not_start_processing(client, case):
    response = client.post("/api/run", json=case, params={"stop_at": "obsolete"})
    assert response.status_code == 404
    assert response.json()["detail"]["stage"] == "obsolete"


from copy import deepcopy

import pytest

from pantry_pit.receipt import digest, verify
from pantry_pit.workflow import STAGES, WorkflowError, known_fields, probe, run


def test_decision_is_deterministic_under_key_reordering(case):
    permuted = dict(reversed(list(case.items())))
    initial = deepcopy(case)
    first = run(case)
    second = run(permuted)
    assert case == initial
    assert first["receipt_sha256"] == second["receipt_sha256"]
    assert first["source_sha256"] == digest(initial)
    assert first["result"] == second["result"]
    assert list(STAGES) == [record["stage"] for record in first["stages"]]


def test_sample_ownership_and_slice_checksum_survive_list_reordering(case):
    def permuted(document):
        copy = deepcopy(document)
        for key in ("exposures", "snapshots", "pickups"):
            copy[key] = list(reversed(copy[key]))
        return dict(reversed(list(copy.items())))

    first = run(case)
    second = run(permuted(case))
    for stage in ("warehouse_split", "donation_samples"):
        assert (
            next(s for s in first["stages"] if s["stage"] == stage)["output_sha256"]
            == next(s for s in second["stages"] if s["stage"] == stage)[
                "output_sha256"
            ]
        )
    assert first["result"] == second["result"]
    assert (
        first["result"]["handoff"]["checksum"]
        == second["result"]["handoff"]["checksum"]
    )
    assert [r["id"] for r in first["result"]["handoff"]["training"]] == [
        r["id"] for r in second["result"]["handoff"]["training"]
    ]
    assert [r["id"] for r in first["result"]["handoff"]["validation"]] == [
        r["id"] for r in second["result"]["handoff"]["validation"]
    ]


def test_mutated_stage_result_is_identified_when_rechecking(case):
    sealed = run(case)
    sealed["stages"][0]["data"]["forged_fact"] = True
    explanation = verify(sealed, case)
    assert explanation["valid"] is False
    assert explanation["receipt_match"] is False
    assert explanation["source_match"] is True
    assert explanation["damaged_stages"] == ["exposure_clock"]


def test_verification_distinguishes_source_amendment_from_receipt_damage(case):
    sealed = run(case)
    replacement = {**case, "new_fact": "recorded elsewhere"}
    status = verify(sealed, replacement)
    assert status["valid"] is False
    assert status["receipt_match"] is True
    assert status["source_checked"] is True
    assert status["source_match"] is False
    assert status["damaged_stages"] == []


def test_undeclared_fields_cannot_replace_a_stage_result(case):
    accidental = {**case, "decision": "signed-off"}
    with pytest.raises(WorkflowError) as problem:
        run(accidental)
    assert problem.value.code == "INVALID_DOCUMENT"
    assert problem.value.fields == [{"field": "decision", "kind": "unexpected"}]
    assert sorted(case) == known_fields()


def test_workflow_stage_output_matches_independent_probe(case):
    stage = "donation_samples"
    result = run(case)
    derived = probe(stage, None)
    assert derived["data"] == result["result"]
    assert derived["output_sha256"] == result["stages"][-1]["output_sha256"]
    assert result["completed"] is True


def test_amendment_replays_both_independently_and_identifies_the_first_change(
    client, case, exception_case
):
    comparison = client.post(
        "/api/compare", json={"original": case, "amendment": exception_case}
    )
    assert comparison.status_code == 200
    report = comparison.json()
    before, after = run(case), run(exception_case)
    assert report["decisions_differ"] is True
    assert report["before"] == before["result"]
    assert report["after"] == after["result"]
    assert report["first_changed_stage"] == report["changes"][0]["stage"]
    assert report["changes"][-1]["stage"] == "donation_samples"


def test_equivalent_documents_do_not_create_an_amendment(client, case):
    comparison = client.post(
        "/api/compare",
        json={"original": case, "amendment": dict(reversed(tuple(case.items())))},
    )
    assert comparison.status_code == 200
    assert comparison.json()["changes"] == []
    assert comparison.json()["first_changed_stage"] is None
    assert comparison.json()["decisions_differ"] is False
