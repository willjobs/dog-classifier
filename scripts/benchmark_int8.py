"""Calibrate a per-channel INT8 candidate and compare on disjoint examples."""
import argparse
import json
from pathlib import Path

from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)

from evaluate import evaluate, examples
from export_models import DEST
from model import ROOT, digest, legacy_image, load_reference


class CalibrationImages(CalibrationDataReader):
    def __init__(self, paths, learner):
        images = [legacy_image(path) for path in paths]
        loader = learner.dls.test_dl(images, bs=1, num_workers=0)
        self.inputs = iter([{"image": batch[0].numpy()} for batch in loader])

    def get_next(self):
        return next(self.inputs, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DEST / "manifest.json").read_text())
    items = examples(manifest["labels"])
    calibration = items[::5]
    held_out = [item for index, item in enumerate(items) if index % 5 != 0]
    learner = load_reference()
    candidate = output / "int8-qdq.onnx"
    quantize_static(
        DEST / manifest["artifacts"]["fp32"]["file"], candidate,
        CalibrationImages([path for path, _ in calibration], learner),
        quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    baseline = manifest["artifacts"]["fp32"]
    manifest["artifacts"] = {
        "fp32": baseline,
        "int8": {"file": str(candidate), "bytes": candidate.stat().st_size, "sha256": digest(candidate)},
    }
    report = evaluate(held_out, learner, manifest)
    report["dataset"] = "Tracked example_dogs JPEGs, every fifth file reserved for calibration"
    report["calibrationFiles"] = [path.name for path, _ in calibration]
    report["int8Artifact"] = manifest["artifacts"]["int8"] | {"file": candidate.name}
    path = output / "int8-evaluation.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
