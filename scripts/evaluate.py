"""Compare the three exported graphs with the online learner."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import softmax

from export_models import DEST, cpu_session
from model import ROOT, legacy_image, load_reference


def examples(labels):
    by_filename = {label.replace(" ", "").lower(): label for label in labels}
    files = sorted((ROOT / "example_dogs").glob("*.jpg"))
    return [(path, by_filename.get(path.stem)) for path in files]


def evaluate(items, learner, manifest):
    files, labels = zip(*items)
    vocabulary = list(learner.dls.vocab)
    if vocabulary != manifest["labels"]:
        raise ValueError("Manifest vocabulary differs from the original learner")
    unknown = set(labels) - set(vocabulary) - {None}
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    targets = np.array([vocabulary.index(label) if label else -1 for label in labels])
    known = targets >= 0
    images = [legacy_image(file) for file in files]
    loader = learner.dls.test_dl(images, bs=12, num_workers=0)
    start = perf_counter()
    ref, _, decoded = learner.get_preds(dl=loader, with_decoded=True)
    results = {"pytorch": (ref.numpy(), (perf_counter() - start) * 1000 / len(items))}
    tensors = np.concatenate([batch[0].numpy() for batch in loader])
    np.testing.assert_array_equal(decoded.numpy(), results["pytorch"][0].argmax(axis=1))

    for variant, artifact in manifest["artifacts"].items():
        session = cpu_session(DEST / artifact["file"])
        session.run(["logits"], {"image": tensors[:1]})
        start = perf_counter()
        logits = np.concatenate([session.run(["logits"], {"image": image[None]})[0]
                                 for image in tensors])
        results[variant] = (softmax(logits, axis=1), (perf_counter() - start) * 1000 / len(items))

    reference = results["pytorch"][0]
    reference_top = reference.argmax(axis=1)
    report = {
        "images": len(items), "labeled": int(known.sum()),
        "classCoverage": len(set(targets[known])), "unmappedFiles": [p.name for p, label in items if not label],
        "paths": {},
    }
    for variant, (probabilities, time_ms) in results.items():
        ranked = np.argsort(-probabilities, axis=1, kind="stable")
        changed = np.flatnonzero(ranked[:, 0] != reference_top)
        delta = np.abs(probabilities - reference)
        report["paths"][variant] = {
            "bytes": (manifest["checkpoint"] if variant == "pytorch" else manifest["artifacts"][variant])["bytes"],
            "correctTop1": int((ranked[known, 0] == targets[known]).sum()),
            "correctTop5": int((ranked[known, :5] == targets[known, None]).any(axis=1).sum()),
            "top1Agreement": len(items) - len(changed),
            "meanAbsProbabilityDelta": float(delta.mean()),
            "maxAbsProbabilityDelta": float(delta.max()),
            "meanMsPerImage": time_ms,
            "disagreements": [
                {"file": files[i].name, "label": labels[i],
                 "reference": vocabulary[reference_top[i]],
                 "referenceConfidence": float(reference[i, reference_top[i]]),
                 "prediction": vocabulary[ranked[i, 0]],
                 "confidence": float(probabilities[i, ranked[i, 0]])}
                for i in changed
            ],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Image root with one subdirectory per exact learner label")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    args = parser.parse_args()
    manifest = json.loads((DEST / "manifest.json").read_text())
    if args.dataset:
        items = [(path, path.parent.name) for path in sorted(args.dataset.glob("*/*"))
                 if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    else:
        items = examples(manifest["labels"])
    if not items:
        parser.error("No images found")
    report = evaluate(items, load_reference(), manifest)
    report["dataset"] = str(args.dataset) if args.dataset else "Tracked example_dogs JPEGs, labels inferred from filenames"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
