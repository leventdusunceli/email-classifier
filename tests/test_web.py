import json
import os
import shutil
import subprocess

import pytest

from common import load_split

SCRIPT = """
import fs from "fs";
import { predict } from "./docs/predict.js";
const model = JSON.parse(fs.readFileSync("docs/model.json"));
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map((t) => predict(model, t))));
"""


@pytest.mark.skipif(not (shutil.which("node") and os.path.exists("models/logisticregression.joblib")),
                    reason="needs Node and a trained baseline")
def test_browser_model_matches_python():
    from classifiers import baseline

    texts = list(load_split()[1].text)
    out = subprocess.run(["node", "--input-type=module", "-e", SCRIPT], input=json.dumps(texts),
                         capture_output=True, text=True, check=True)
    for text, (label, confidence) in zip(texts, json.loads(out.stdout), strict=True):
        expected, probability = baseline.predict(text)
        assert label == expected and abs(confidence - probability) < 0.01, text
