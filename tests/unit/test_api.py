"""API tests: the real app with a small model taught on a fake fleet (no MLflow needed)."""

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from aerowatch.api.main import create_app
from aerowatch.api.model_store import LoadedModel, to_moments
from aerowatch.api.schemas import PredictRequest
from aerowatch.api.settings import Settings
from aerowatch.features.build import build_flight_table
from aerowatch.features.condition_norm import SENSORS, HealthyEngineModel
from aerowatch.models.pipeline import predict_flights
from aerowatch.models.rul import RulModel

# about half the largest real value of each sensor (docs/data/ranges.csv)
TYPICAL = {
    "T24": 320, "T30": 770, "T48": 1000, "T50": 690, "P15": 10, "P2": 8, "P21": 10, "P24": 13,
    "Ps30": 230, "P40": 230, "P50": 8, "Nf": 1150, "Nc": 4460, "Wf": 2.9,
}  # fmt: skip
TOKEN = "test-token"  # noqa: S105  (a test-only value)
MOMENTS = 20


def _flight(rng: np.random.Generator, cycle: int, wear: float) -> dict[str, Any]:
    """One fake flight in request form; every sensor drifts up with wear."""
    flight: dict[str, Any] = {"cycle": cycle, "flight_class": 2, "t": list(range(MOMENTS))}
    flight |= {"alt": rng.uniform(5000, 30000, MOMENTS).tolist()}
    flight |= {"Mach": rng.uniform(0.2, 0.7, MOMENTS).tolist()}
    flight |= {"TRA": rng.uniform(30, 80, MOMENTS).tolist()}
    flight |= {"T2": rng.uniform(450, 520, MOMENTS).tolist()}
    for sensor in SENSORS:
        base = TYPICAL[sensor] * (1 + np.asarray(flight["alt"]) / 1e6 + wear / 100)
        flight[sensor] = (base * (1 + rng.normal(0, 0.0005, MOMENTS))).tolist()
    return flight


def _engine(unit: int, flights: int = 12, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed + unit)
    rows = [_flight(rng, c, max(0, c - flights // 2) * 0.5) for c in range(1, flights + 1)]
    return {"file": "DS99", "unit": unit, "flights": rows}


def _fake_model() -> LoadedModel:
    """Teach the real pipeline on 6 fake engines; health and rul come from the fake life."""
    request = PredictRequest.model_validate({"engines": [_engine(u) for u in range(1, 7)]})
    moments = to_moments(request)
    moments["rul"] = 12 - moments["cycle"]
    moments["health_state"] = (moments["cycle"] <= 6).astype(int)
    healthy = HealthyEngineModel().fit(moments)
    rul = RulModel().fit(build_flight_table(moments, healthy, with_label=False))
    return LoadedModel(predict=lambda m: predict_flights(m, healthy, rul), version="7")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not see AEROWATCH_* settings from the terminal (e.g. a real admin token)."""
    import os

    for name in [n for n in os.environ if n.startswith("AEROWATCH_")]:
        monkeypatch.delenv(name)


@pytest.fixture(scope="module")
def model() -> LoadedModel:
    return _fake_model()


@pytest.fixture
def client(model: LoadedModel) -> Iterator[TestClient]:
    settings = Settings(admin_token=SecretStr(TOKEN), max_engines=3, _env_file=None)  # type: ignore[call-arg]
    with TestClient(create_app(settings, loader=lambda _: model)) as test_client:
        yield test_client


def test_health_reports_the_loaded_version(client: TestClient) -> None:
    body = client.get("/api/v1/health").json()
    assert body["status"] == "success"
    assert body["data"]["model_version"] == "7"
    assert body["data"]["model_alias"] == "champion"


def test_predict_answers_each_engine_for_its_newest_flight(client: TestClient) -> None:
    engines = [_engine(1, seed=100), _engine(2, flights=8, seed=100)]
    response = client.post("/api/v1/predict", json={"engines": engines})
    assert response.status_code == 200
    answers = response.json()["data"]
    assert [(a["unit"], a["cycle"]) for a in answers] == [(1, 12), (2, 8)]
    for a in answers:
        assert a["rul_low"] <= a["rul_middle"] <= a["rul_high"]
        assert a["status"] in {"CRITICAL", "WARNING", "MONITOR", "EARLY_WEAR"}
        assert a["model_version"] == "7"
    assert "X-Request-ID" in response.headers and "X-Process-Time-Ms" in response.headers


def test_api_gives_exactly_what_the_model_gives(client: TestClient, model: LoadedModel) -> None:
    engine = _engine(3, seed=200)
    answer = client.post("/api/v1/predict", json={"engines": [engine]}).json()["data"][0]
    direct = model.predict(to_moments(PredictRequest.model_validate({"engines": [engine]})))
    newest = direct.sort_values("cycle").iloc[-1]
    assert answer["rul_middle"] == pytest.approx(max(0.0, round(newest["middle"], 1)))


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda f: f.update(T50=f["T50"][:-1]), "T50: 19 values"),
        (lambda f: f.update(alt=[1e9] * MOMENTS), "alt.0: Input should be less than or equal to"),
        (
            lambda f: f.update(P2=[-1.0] * MOMENTS),
            "P2.0: Input should be greater than or equal to 0",
        ),
        (lambda f: f.update(t=[5.0] * MOMENTS), "t must increase"),
        (lambda f: f.update(Wf=["fast"] * MOMENTS), "Wf"),
        (lambda f: f.update(flight_class=4), "flight_class"),
        (lambda f: f.pop("Nc"), "Nc"),
    ],
)
def test_bad_flights_are_refused_with_a_clear_reason(
    client: TestClient, change: Any, problem: str
) -> None:
    engine = _engine(1)
    change(engine["flights"][0])
    response = client.post("/api/v1/predict", json={"engines": [engine]})
    assert response.status_code == 422
    assert response.json()["status"] == "error"
    assert problem in response.json()["error"]


def test_duplicate_flights_and_too_many_engines_are_refused(client: TestClient) -> None:
    engine = _engine(1)
    engine["flights"].append(engine["flights"][0])
    assert client.post("/api/v1/predict", json={"engines": [engine]}).status_code == 422
    many = [_engine(u, flights=3) for u in range(1, 5)]
    response = client.post("/api/v1/predict", json={"engines": many})
    assert response.status_code == 413
    assert "at most 3 engines" in response.json()["error"]


def test_reload_needs_the_token(client: TestClient) -> None:
    assert client.post("/api/v1/admin/reload").status_code == 401
    wrong = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": "nope"})
    assert wrong.status_code == 401
    right = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": TOKEN})
    assert right.json()["data"] == {"previous_version": "7", "model_version": "7"}


@pytest.mark.parametrize("token", [None, ""])
def test_reload_is_off_without_a_token(model: LoadedModel, token: str | None) -> None:
    settings = Settings(admin_token=token, _env_file=None)  # type: ignore[call-arg, arg-type]
    with TestClient(create_app(settings, loader=lambda _: model)) as client:
        empty = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": ""})
        assert empty.status_code == 403


def test_metrics_count_requests(client: TestClient) -> None:
    client.get("/api/v1/health")
    metrics = client.get("/metrics").text
    assert "http_requests_total" in metrics
    assert "http_request_duration_seconds" in metrics


def test_status_thresholds_come_from_settings() -> None:
    from aerowatch.api.model_store import status_of

    settings = Settings(critical_below=5, warning_below=30, _env_file=None)  # type: ignore[call-arg]
    assert status_of(4, False, settings)[0] == "CRITICAL"
    assert status_of(20, False, settings)[0] == "WARNING"
    assert status_of(45, False, settings)[0] == "MONITOR"
    assert status_of(45, True, settings)[0] == "EARLY_WEAR"
    with pytest.raises(ValueError, match="critical_below"):
        Settings(critical_below=30, warning_below=10, _env_file=None)  # type: ignore[call-arg]


def test_engine_order_of_moments_does_not_matter(model: LoadedModel) -> None:
    request = PredictRequest.model_validate({"engines": [_engine(4)]})
    moments = to_moments(request)
    shuffled = moments.sample(frac=1, random_state=0)
    left, right = model.predict(moments), model.predict(shuffled)
    pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))


def test_reload_failure_keeps_the_old_model(model: LoadedModel) -> None:
    calls = {"n": 0}

    def flaky_loader(_: Settings) -> LoadedModel:
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("MLflow is down")
        return model

    settings = Settings(admin_token=SecretStr(TOKEN), _env_file=None)  # type: ignore[call-arg]
    app = create_app(settings, loader=flaky_loader)
    with TestClient(app, raise_server_exceptions=False) as client:
        failed = client.post("/api/v1/admin/reload", headers={"X-Admin-Token": TOKEN})
        assert failed.status_code == 500
        assert client.get("/api/v1/health").json()["data"]["model_version"] == "7"
        answer = client.post("/api/v1/predict", json={"engines": [_engine(1)]})
        assert answer.status_code == 200


def test_unexpected_errors_hide_details_but_give_the_request_id() -> None:
    def broken(_: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("secret path C:/models/x")

    broken_model = LoadedModel(predict=broken, version="9")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    app = create_app(settings, loader=lambda _: broken_model)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/predict", json={"engines": [_engine(1)]}, headers={"X-Request-ID": "abc123"}
        )
    body = response.json()
    assert response.status_code == 500
    assert "secret path" not in body["error"]
    assert body["request_id"] == "abc123"


def test_the_callers_request_id_is_echoed(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"X-Request-ID": "my-id-42"})
    assert response.headers["X-Request-ID"] == "my-id-42"
    assert response.json()["request_id"] == "my-id-42"


def test_too_large_requests_are_refused_before_reading(model: LoadedModel) -> None:
    settings = Settings(max_request_mb=0.001, _env_file=None)  # type: ignore[call-arg]
    with TestClient(create_app(settings, loader=lambda _: model)) as client:
        response = client.post("/api/v1/predict", json={"engines": [_engine(1)]})
        assert response.status_code == 413
        assert "larger than 0.001 MB" in response.json()["error"]
        small = client.post("/api/v1/predict", content=b"{}", headers={"Content-Length": "x"})
        assert small.status_code == 400


def test_log_lines_are_json_with_the_request_id() -> None:
    import json
    import logging

    from aerowatch.api.log_setup import JsonFormatter, request_id

    token = request_id.set("rid-1")
    try:
        record = logging.LogRecord(
            "aerowatch.test", logging.INFO, "x.py", 1, "hello %s", ("you",), None
        )
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id.reset(token)
    assert line["message"] == "hello you"
    assert line["level"] == "INFO"
    assert line["request_id"] == "rid-1"


def test_home_opens_the_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_answer_all_gives_every_flight_and_matches_asking_flight_by_flight(
    client: TestClient,
) -> None:
    engine = _engine(5, seed=300)
    every = client.post("/api/v1/predict?answer=all", json={"engines": [engine]}).json()["data"]
    assert [a["cycle"] for a in every] == list(range(1, 13))
    for cut in (1, 6, 12):  # the history so far, as in real time
        so_far = engine | {"flights": engine["flights"][:cut]}
        newest = client.post("/api/v1/predict", json={"engines": [so_far]}).json()["data"][0]
        assert newest == every[cut - 1]


def test_unknown_answer_mode_is_refused(client: TestClient) -> None:
    response = client.post("/api/v1/predict?answer=some", json={"engines": [_engine(1)]})
    assert response.status_code == 422
    assert "answer" in response.json()["error"]


def test_range_width_is_computed(client: TestClient) -> None:
    answer = client.post("/api/v1/predict", json={"engines": [_engine(1)]}).json()["data"][0]
    assert answer["range_width"] == pytest.approx(answer["rul_high"] - answer["rul_low"], abs=0.11)


def test_liveness_needs_no_model(client: TestClient) -> None:
    assert client.get("/api/v1/health/live").json()["data"] == {"status": "alive"}
    assert client.get("/api/v1/health/ready").json()["data"]["model_version"] == "7"


def test_docs_show_rules_examples_errors_and_the_lock(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    predict = spec["paths"]["/api/v1/predict"]["post"]
    assert {"413", "422", "500"} <= set(predict["responses"])
    body = predict["requestBody"]["content"]["application/json"]
    assert "two flights" in body["examples"]
    reload_ = spec["paths"]["/api/v1/admin/reload"]["post"]
    assert reload_["security"] == [{"APIKeyHeader": []}]
    flight = spec["components"]["schemas"]["Flight"]["properties"]["T50"]["items"]
    assert flight["maximum"] == 2749.6 and "°R" in flight["description"]
    assert [t["name"] for t in spec["tags"]] == ["Health", "RUL", "Admin"]


def test_large_answers_are_compressed(client: TestClient) -> None:
    response = client.get("/openapi.json", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-encoding"] == "gzip"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            lambda f: f.update(Mach=[float("nan")] * MOMENTS),
            "Mach.0: Input should be a finite number",
        ),
        (
            lambda f: f.update(T30=[float("inf")] * MOMENTS),
            "T30.0: Input should be a finite number",
        ),
        (lambda f: f.update(t=[], alt=[]), "t: List should have at least 1 item"),
        (lambda f: f.update(Nf=[True] * MOMENTS), "Nf.0: Input should be a valid number"),
        (lambda f: f.update(cycle=0), "cycle: Input should be greater than or equal to 1"),
        (lambda f: f.update(cycle="1"), "cycle: Input should be a valid integer"),
    ],
)
def test_more_bad_values_are_refused(client: TestClient, change: Any, problem: str) -> None:
    engine = _engine(1, flights=1)
    change(engine["flights"][0])
    body = json.dumps({"engines": [engine]})  # NaN and infinity as JavaScript writes them
    response = client.post(
        "/api/v1/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert problem in response.json()["error"]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda e: e.update(unit=0), "unit: Input should be greater than or equal to 1"),
        (lambda e: e.update(file="DS02; drop"), "file: String should match pattern"),
        (lambda e: e.update(flights=[]), "flights: List should have at least 1 item"),
        (lambda e: e.update(flights=e["flights"][1:]), "flights 1 are missing"),
        (
            lambda e: e.update(flights=e["flights"][:3] + e["flights"][5:]),
            "flights 4, 5 are missing",
        ),
    ],
)
def test_bad_engines_are_refused(client: TestClient, change: Any, problem: str) -> None:
    engine = _engine(1, flights=8)
    change(engine)
    response = client.post("/api/v1/predict", json={"engines": [engine]})
    assert response.status_code == 422
    assert problem in response.json()["error"]


def test_an_empty_batch_and_duplicate_engines_are_refused(client: TestClient) -> None:
    empty = client.post("/api/v1/predict", json={"engines": []})
    assert empty.status_code == 422 and "at least 1 item" in empty.json()["error"]
    twice = client.post("/api/v1/predict", json={"engines": [_engine(1, 3), _engine(1, 3)]})
    assert twice.status_code == 422 and "only once" in twice.json()["error"]


def test_every_real_measurement_range_fits_inside_the_limits() -> None:
    """The limits must never refuse real data: every value in the 9 files lies inside them."""
    from pathlib import Path

    from aerowatch.api.schemas import Flight

    ranges = pd.read_csv(Path(__file__).parents[2] / "docs/data/ranges.csv")
    fields = Flight.model_json_schema()["properties"]
    for row in ranges[ranges["group"].isin(["W", "X_s"])].itertuples():
        rule = fields[row.name]["items"]
        assert rule["minimum"] <= row.true_min and row.true_max <= rule["maximum"], row.name
