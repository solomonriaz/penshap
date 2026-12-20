import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from penshap import LABELS, explain
from penshap.features import encode
from penshap.runtime import Runtime, softmax, unpack

examples = json.loads(Path("docs/examples.json").read_text())
net = Runtime.load()


def test_top_pair_and_sign_reversal():
    paths = examples[9]["paths"]
    report = explain(paths)
    assert report["favor"] == "cat" and report["against"] == "dog"
    reverse = net.inspect(paths, "dog", "cat")
    assert_allclose(reverse["shapley"], -np.array(report["shapley"]))
    assert_allclose(reverse["margin"], -report["margin"])
    assert_allclose(report["base"] + sum(report["shapley"]), report["margin"])
    assert report["margin_without_stroke"][0] < 0
    with pytest.raises(ValueError, match="different classes"):
        net.inspect(paths, "cat", "cat")


def test_stroke_order_only_permutes_the_explanation():
    paths = examples[14]["paths"]
    order = np.random.default_rng(82).permutation(len(paths))
    a = net.inspect(paths)
    b = net.inspect([paths[i] for i in order])
    assert_allclose(a["margin"], b["margin"], atol=1e-6)
    assert_allclose(np.array(a["shapley"])[order], b["shapley"], atol=1e-6)


def test_batched_scoring_and_individual_predictions_agree():
    data = [encode(item["paths"]) for item in examples]
    scores = softmax(
        net.logits(np.vstack(data), np.array([len(x) for x in data]), batch=3)
    )
    for item, score in zip(examples, scores, strict=True):
        pred = net.inspect(item["paths"])["predictions"]
        assert_allclose(score, [pred[label] for label in LABELS], atol=1e-12)
        assert np.isclose(score.sum(), 1)


def test_corruption_is_reported():
    info = json.loads(Path("docs/model.json").read_text())
    with pytest.raises(ValueError, match="manifest"):
        unpack(info, b"truncated")


def test_cli_from_json(tmp_path):
    file = tmp_path / "paths.json"
    file.write_text(json.dumps(examples[29]["paths"]))
    output = subprocess.check_output(
        [sys.executable, "-m", "penshap", str(file), "--json"]
    )
    result = json.loads(output)
    assert len(result["predictions"]) == len(LABELS)
    assert len(result["shapley"]) == len(examples[29]["paths"])


@pytest.mark.skipif(
    not shutil.which("node"), reason="Node.js required for cross-runtime check"
)
@pytest.mark.parametrize("variant", ["base", "adapted"])
def test_browser_numpy_parity_across_gallery(variant):
    model = net if variant == "base" else Runtime.load("docs/adapted")
    paths = [record["paths"] for record in examples]
    paths.append([[[21.34, 25], [11, 9], [11, 9], [17.22, 8]], [[31.2, 1]]])
    raw = subprocess.check_output(
        ["node", "tests/js-parity.mjs", variant], input=json.dumps(paths).encode()
    )
    for strokes, js in zip(paths, json.loads(raw), strict=True):
        report = model.inspect(strokes)
        assert_allclose(
            js["probabilities"], [report["predictions"][k] for k in LABELS], atol=3e-6
        )
        assert_allclose(js["phi"], report["shapley"], atol=1e-5)
        assert_allclose(js["without"], report["margin_without_stroke"], atol=1e-5)
        assert_allclose(js["without"], js["masks"], atol=1e-10)
        assert_allclose(js["base"] + sum(js["phi"]), js["margin"], atol=1e-10)


def test_same_ink_can_flip_a_clock():
    clock = next(e["paths"] for e in examples if e["label"] == "clock")
    plain = explain(clock)
    split = explain(clock, intervention="all")
    robust = explain(clock, model="adapted", intervention="all")
    assert (plain["favor"], split["favor"], robust["favor"]) == (
        "clock",
        "pizza",
        "clock",
    )
    assert len(split["shapley"]) > len(plain["shapley"])
    assert len(split["shapley"]) == len(robust["shapley"])
    with pytest.raises(ValueError, match="expected"):
        explain(clock, model="missing")
    with pytest.raises(ValueError, match="unknown"):
        explain(clock, intervention="other")
