"""Regression tests through the JSON and photo transport boundaries."""
import json
import logging
from types import SimpleNamespace
from contextlib import nullcontext

import numpy as np
from PIL import Image
import pytest

import vision
from blur_detector import BlurDetector
from decision import CullDecider
from exposure import ExposureMeter
from eye_focus import EYE_FOCUS_SCHEMA
from models import ImageMetrics
from people import FaceGeometryDetector
from vision import CANARY_SCHEMA, FOCUS_SCHEMA, TAG_SCHEMA, TRIAGE_SCHEMA, OllamaVisionAnalyzer


@pytest.fixture
def transport(monkeypatch):
    state = SimpleNamespace(calls=[], response={}, status=200, envelope=None, digest="mock-digest", sessions=[])

    def request(session, method, url, **kwargs):
        assert session.trust_env is False
        assert kwargs["allow_redirects"] is False
        state.calls.append((method, url, kwargs["json"]))
        state.sessions.append(session)
        if url.endswith("/api/tags"):
            data = {"models": [{"name": "mock:latest", "digest": state.digest}]}
        elif url.endswith("/api/version"):
            data = {"version": "test-version"}
        else:
            value = state.response
            if callable(value):
                value = value(kwargs["json"])
            if not isinstance(value, str):
                value = json.dumps(value)
            data = {"model": "mock:latest", "done": True, "done_reason": "stop", "response": value}
            if state.envelope is not None:
                data = state.envelope
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        return nullcontext(SimpleNamespace(status_code=state.status, iter_content=lambda **_: [body]))

    monkeypatch.setattr(vision.requests.Session, "request", request)
    return state


def analyzer(host="http://localhost:11434", opt_in=False):
    a = object.__new__(OllamaVisionAnalyzer)
    a.host = host
    a.allow_remote = opt_in
    a.model = "mock:latest"
    a.context_tokens = 4096
    a.timeout = 10
    a.logger = logging.getLogger("test.vision")
    a.use_detail_crop = True
    a.blur_detector = BlurDetector()
    a.exposure_meter = ExposureMeter()
    return a


def test_photo_transport_blocks_remote_and_redirects_by_default(transport, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8765")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8765")
    for host in ("https://remote.invalid", "http://localhost@remote.invalid",
                 "http://127.0.0.1:11434/redirect"):
        with pytest.raises(vision.VisionUnavailable):
            analyzer(host)._generate("synthetic", ["mock-image"])
    assert not transport.calls

    transport.status = 307
    with pytest.raises(vision.BackendUnavailable, match="307"):
        analyzer()._generate("synthetic", ["mock-image"])
    assert [call[1] for call in transport.calls] == ["http://127.0.0.1:11434/api/generate"]

    transport.status = 200
    analyzer("https://remote.invalid", opt_in=True)._generate("synthetic", ["mock-image"])
    assert transport.calls[-1] == ("POST", "https://remote.invalid/api/generate",
                                    transport.calls[-1][2])
    assert transport.calls[-1][2]["images"] == ["mock-image"]


@pytest.mark.parametrize("reply,schema", [
    ({"description": None, "keywords": "hand"}, TAG_SCHEMA),
    ({"description": "A tree", "keywords": "tree"}, TAG_SCHEMA),
    ({"description": "A tree", "keywords": [3]}, TAG_SCHEMA),
    ({"description": "   ", "keywords": []}, TAG_SCHEMA),
    ({"subject_sharpness": "extra sharp", "reason": "edges"}, FOCUS_SCHEMA),
    ({"subject_sharpness": "sharp"}, FOCUS_SCHEMA),
    ([], FOCUS_SCHEMA),
    ({"subject": "person", "subject_box": [False, 0, 1000, 1000], "detail_boxes": [],
      "orientation": "upright", "subject_sharpness": "sharp", "exposure": "good",
      "framing": "strong", "technical_issues": [], "verdict": "keep", "verdict_reason": ""}, TRIAGE_SCHEMA),
])
def test_local_schema_validation_rejects_malformed_parseable_responses(transport, reply, schema):
    transport.response = reply
    a = analyzer()
    with pytest.raises(ValueError):
        a._generate_json("synthetic", ["mock-image"], schema)
    if schema is TAG_SCHEMA:
        assert a.describe(Image.new("RGB", (40, 40)), overview="mock-image") == ("", [])


def test_canary_requires_one_exact_normalized_label(transport, monkeypatch):
    monkeypatch.setattr(vision.random, "choice", lambda options: options[0])
    a = analyzer()
    transport.response = {"colour": "red, green, blue", "shape": "circle square triangle"}
    with pytest.raises(vision.ModelCannotSee):
        a.verify_can_see()
    transport.response = {"colour": " RED ", "shape": " Circle "}
    a.verify_can_see()
    assert transport.calls[-1][2]["format"] == CANARY_SCHEMA


def test_patch_ids_must_be_unique_and_refer_to_sent_images(transport):
    a = analyzer()
    patch = {"patch": 1, "detail": "eye", "focus": "sharp", "reason": "iris edges"}
    reply = {"context_focus": "sharp", "context_reason": "subject", "patches": [patch]}
    transport.response = reply
    assert a._generate_json("synthetic", ["context", "patch"], EYE_FOCUS_SCHEMA) == reply
    for invalid in ([], [patch, patch], [dict(patch, patch=2)], [dict(patch, patch=True)]):
        transport.response = dict(reply, patches=invalid)
        with pytest.raises(ValueError):
            a._generate_json("synthetic", ["context", "patch"], EYE_FOCUS_SCHEMA)


def test_model_digest_and_version_are_verified_over_the_same_safe_transport(monkeypatch):
    versions = {"127.0.0.1": "1", "127.0.0.1:1234": "1"}
    digests = dict.fromkeys(versions, "original digest")

    def request(host, route, **kwargs):
        key = host.removeprefix("http://")
        if route == "/api/version":
            return {"version": versions[key]}
        return {"models": [{"name": "mock:latest", "digest": digests[key]}]}

    monkeypatch.setattr(vision, "ollama_request", request)
    from batch import BatchCuller
    runtime = BatchCuller(ollama_model="mock:latest", ollama_host="http://127.0.0.1:1234",
                          runtime_equivalent_host="http://127.0.0.1", verify_vision=False)
    normal = BatchCuller(ollama_model="mock:latest", ollama_host="http://127.0.0.1", verify_vision=False)
    assert runtime.analysis_identity == normal.analysis_identity
    digests["127.0.0.1:1234"] = "new digest"
    with pytest.raises(vision.ModelChanged):
        runtime.analyzer.check_model()
    with pytest.raises(vision.ModelChanged):
        BatchCuller(ollama_model="mock:latest", ollama_host="http://127.0.0.1:1234",
                    runtime_equivalent_host="http://127.0.0.1", verify_vision=False)


def test_near_blank_raw_and_ambiguous_rendered_rejections_require_review():
    def verdict(issue, *, is_raw=False, sharpness=0, veto=True):
        metrics = ImageMetrics.from_triage(
            dict(verdict="delete", exposure="badly_over", subject_sharpness="unusable",
                 technical_issues=[issue]),
            cv_sharpness=sharpness, exposure_stats={"blown_fraction": .999},
        )
        metrics.is_raw = is_raw
        return CullDecider(sharp_evidence_vetoes_delete=veto).decide(metrics)[0]

    assert verdict("completely white", is_raw=True) == "Review"
    assert verdict("lens cap") == "Review"  # Wrong type of defect for the measurement.
    assert verdict("not completely white") == "Review"
    assert verdict("completely white") == "Delete"
    assert verdict("completely white", sharpness=1) == "Review"
    assert verdict("completely white", sharpness=1, veto=False) == "Delete"


def test_repeated_detector_dimensions_never_count_as_independent_votes():
    sizes = []

    class Detector:
        score = .92

        def setInputSize(self, size):
            sizes.append(size)

        def detect(self, pixels):
            values = [10, 10, 48, 48, 15, 15, 45, 15, 30, 25, 16, 40, 45, 40, self.score]
            return None, np.array([values], dtype=np.float32)

    detector = object.__new__(FaceGeometryDetector)
    detector.det = Detector()
    image = Image.new("RGB", (600, 400), "gray")
    assert detector.detect_boxes(image) == []
    assert sizes == [(600, 400)]
    detector.det.score = .95
    assert len(detector.detect_boxes(image)) == 1


def test_disjoint_detail_box_does_not_admit_incidental_eye_crop(monkeypatch):
    a = analyzer()
    calls = []

    def reply(prompt, views, schema):
        calls.append(schema)
        if schema is TRIAGE_SCHEMA:
            return dict(subject="person on left", subject_box=[0, 0, 480, 900],
                        detail_boxes=[[640, 100, 960, 600]], orientation="upright",
                        subject_sharpness="sharp", exposure="good", framing="fine",
                        technical_issues=[], verdict="keep", verdict_reason="")
        assert schema is FOCUS_SCHEMA
        return dict(subject_sharpness="acceptable", reason="subject is usable")

    monkeypatch.setattr(a, "_generate_json", reply)
    incidental = [.67, .1, .2, .4, .72, .24, .81, .24, .76, .28, .71, .35, .81, .35, .98]
    metrics = a.triage(Image.new("RGB", (1000, 800), "gray"), eye_geometry=[incidental])
    assert calls == [TRIAGE_SCHEMA, FOCUS_SCHEMA]
    assert metrics.eye_focus == [] and metrics.subject_sharpness == "acceptable"
