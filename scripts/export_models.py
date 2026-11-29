"""Export the original learner as FP32 plus native and portable FP16 ONNX."""
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxconverter_common.float16 import convert_float_to_float16

from model import CHECKPOINT, ROOT, SOURCE_SHA, digest, legacy_image, load_reference

DEST = ROOT / "public/models"


def portable_half(model):
    # Keep the portable graph's arithmetic in FP32, but round the large weights
    # to FP16 on disk. ONNX Runtime can fold these constant casts at load time.
    for index, tensor in enumerate(model.graph.initializer):
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 1024:
            continue
        name = tensor.name
        weight = numpy_helper.to_array(tensor)
        stored = numpy_helper.from_array(weight.astype(np.float16), f"{name}.fp16")
        model.graph.initializer[index].CopyFrom(stored)
        cast = helper.make_node("Cast", [stored.name], [name], to=TensorProto.FLOAT)
        model.graph.node.insert(0, cast)
    return model


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def main():
    learner = load_reference()
    test = learner.dls.test_dl([legacy_image(ROOT / "example_dogs/beagle.jpg")], num_workers=0)
    (example,) = test.one_batch()
    crop = next(transform for transform in test.after_item.fs
                if type(transform).__name__ == "RandomResizedCrop")
    normalizer = next(transform for transform in test.after_batch.fs
                      if type(transform).__name__ == "Normalize")
    labels = list(learner.dls.vocab)
    assert tuple(example.shape) == (1, 3, 128, 128) and len(set(labels)) == 150
    with torch.inference_mode():
        expected = learner.model(example).as_subclass(torch.Tensor).numpy()
    assert expected.shape == (1, len(labels))
    probe = ((torch.arange(example.numel()) % 29 - 14).float() / 16).reshape(example.shape)
    with torch.inference_mode():
        probe_logits = learner.model(probe).flatten().tolist()
    manifest = {
        "schema": 1,
        "checkpoint": {"name": CHECKPOINT.name, "bytes": CHECKPOINT.stat().st_size, "sha256": SOURCE_SHA},
        "input": {
            "name": "image", "shape": list(example.shape), "layout": "NCHW", "type": "float32",
            "color": "RGB", "divisor": 255, "resize": list(crop.final_size),
            "crop": list(crop.size), "resample": "pillow-bilinear",
            "exifClockwise": {"3": 180, "6": 90, "8": 270},
            "mean": normalizer.mean.flatten().tolist(), "std": normalizer.std.flatten().tolist(),
        },
        "output": {"name": "logits", "shape": list(expected.shape), "type": "float32", "topK": 5},
        "probe": {"logits": probe_logits, "maxLogitError": 0.08},
        "labels": labels,
        "artifacts": {},
    }
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as directory:
        fp32 = Path(directory) / "fp32.onnx"
        torch.onnx.export(learner.model, (example.as_subclass(torch.Tensor),), fp32,
                          input_names=["image"], output_names=["logits"], opset_version=17)
        fp32_output = cpu_session(fp32).run(["logits"], {"image": example.numpy()})[0]
        np.testing.assert_allclose(fp32_output, expected, atol=1e-4, rtol=1e-4)

        wasm = Path(directory) / "fp16-weights.onnx"
        onnx.save(portable_half(onnx.load(fp32)), wasm)
        native = Path(directory) / "fp16.onnx"
        onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True,
                                         min_positive_val=0, max_finite_val=65504), native)
        paths = {"fp32": fp32, "fp16Weights": wasm, "fp16": native}
        for variant, path in paths.items():
            onnx.checker.check_model(path, full_check=True)
            session = cpu_session(path)
            logits = session.run(["logits"], {"image": example.numpy()})[0]
            assert logits.shape == expected.shape and np.isfinite(logits).all()
            probe_output = session.run(["logits"], {"image": probe.numpy()})[0].flatten()
            np.testing.assert_allclose(probe_output, probe_logits,
                                       atol=manifest["probe"]["maxLogitError"], rtol=0)
            sha = digest(path)
            filename = f"{path.stem}-{sha[:12]}.onnx"
            manifest["artifacts"][variant] = {"file": filename, "bytes": path.stat().st_size, "sha256": sha}
            print(variant, path.stat().st_size, "smoke max logit delta", np.max(np.abs(logits - expected)))
        for variant, path in paths.items():
            path.replace(DEST / manifest["artifacts"][variant]["file"])
        manifest_path = Path(directory) / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        manifest_path.replace(DEST / manifest_path.name)


if __name__ == "__main__":
    main()
