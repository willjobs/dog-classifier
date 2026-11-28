"""Write deterministic image fixtures and their original learner outputs."""
import json

import numpy as np
from PIL import Image

from evaluate import examples
from model import ROOT, legacy_image, load_reference


def generated_image(width, height):
    y, x = np.mgrid[:height, :width]
    return np.stack(((7 * x + y) % 256, (11 * y + x // 3) % 256,
                     (15 * x + 9 * y) % 256, (21 * x + 32 * y) % 256), axis=2).astype(np.uint8)


def main():
    root = ROOT / "tests"
    directory = root / "fixtures"
    directory.mkdir(exist_ok=True)
    learner = load_reference()
    image = Image.fromarray(generated_image(213, 97))
    exif = image.getexif()
    exif[274] = 8
    oriented = directory / "asymmetric.png"
    image.save(oriented, exif=exif)
    image = Image.open(ROOT / "example_dogs/beagle.jpg").convert("RGB")
    exif = image.getexif()
    exif[274] = 6
    rotated = directory / "rotated.jpg"
    image.transpose(Image.Transpose.ROTATE_90).save(rotated, quality=95, exif=exif)

    loader = learner.dls.test_dl([legacy_image(oriented)], num_workers=0)
    (tensor,) = loader.one_batch()
    tensor.numpy().astype("<f4").tofile(directory / "asymmetric.nchw.f32")
    paths = {
        "Beagle": ROOT / "example_dogs/beagle.jpg",
        "Dalmatian": ROOT / "example_dogs/dalmatian.jpg",
        "Golden Retriever": ROOT / "example_dogs/goldenretriever.jpg",
        "Shiba Inu": ROOT / "example_dogs/shibainu.jpg",
        "rotated.jpg": rotated,
    }
    reference = {}
    for label, path in paths.items():
        _, _, probabilities = learner.predict(legacy_image(path))
        reference[label] = [{"label": learner.dls.vocab[i], "confidence": float(probabilities[i])}
                            for i in probabilities.argsort(descending=True)[:5]]
    (root / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")

    corpus = examples(list(learner.dls.vocab))
    loader = learner.dls.test_dl([legacy_image(path) for path, _ in corpus], bs=12, num_workers=0)
    (probabilities, _) = learner.get_preds(dl=loader)
    probabilities.numpy().astype("<f4").tofile(directory / "example-probabilities.f32")
    names = [{"file": path.name, "label": label} for path, label in corpus]
    (directory / "example-labels.json").write_text(json.dumps(names, indent=2) + "\n")


if __name__ == "__main__":
    main()
