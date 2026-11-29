# Technical Details - 2026

This document is mostly AI-generated (apologies in advance! I moved it out of the README for this reason). It includes more detail on exactly how the ONNX stuff works, how the quantizations's impact on accuracy was impacted, and some stuff about hosting it.

## Model and preprocessing

The app uses the original `models/dogs_online_resnet50_cpu.pkl` from the training repository. The pickle is 103,489,479 bytes and contains a fastai ResNet-50 with 150 classes. The Streamlit wrapper pinned fastai 2.2.5, PyTorch 1.7.1+cpu, torchvision 0.8.2+cpu, and Pillow 8.0.1. The export environment uses Python 3.11, fastai 2.7.18, PyTorch 2.5.1+cpu, and Pillow 11.3.0. This combination loads the original CPU pickle without edits or compatibility shims. Pillow 11.3 retains the legacy horizontal-then-vertical resampling order. Pillow 13 can switch the pass order for some aspect ratios. [Original Streamlit wrapper](https://github.com/willjobs/streamlit-dogs/blob/6bab64e219420820640e9934373124d46f29c7b4/dogs_app.py) · [Original dependency pins](https://github.com/willjobs/streamlit-dogs/blob/6bab64e219420820640e9934373124d46f29c7b4/requirements.txt)

The serialized validation pipeline decodes to RGB, applies the wrapper’s EXIF rotations for tags 3, 6, and 8, resizes the entire image to 152 × 152 with Pillow-style bilinear resampling, and center-crops 128 × 128. It scales bytes by 255 and applies ImageNet channel normalization. Validation uses an identity affine grid in fastai, which introduces small floating-point interpolations. The browser uses the underlying unwarped pixels. JPEG decoding uses the browser codec and can differ slightly from Pillow. The browser’s PNG tensor matched the original transparent, rotated fixture within 0.00004 normalized units.

The [model manifest](public/models/manifest.json) records the checkpoint hash, full vocabulary in learner order, transform parameters, and SHA-256 identifiers for the ONNX files. ONNX opset 17 takes one FP32 NCHW `image` tensor of shape `[1, 3, 128, 128]` and returns FP32 `logits` of shape `[1, 150]`. The app applies softmax once and displays the five highest probabilities to two decimal places.

## Export and evaluate

Use a separate Python 3.11 environment with the pinned Linux/x86-64 CPU conversion dependencies. The export script checks the original pickle’s SHA-256 before deserialization. It exports all three graphs, checks them with ONNX and executes them with ONNX Runtime CPU before installing the versioned assets.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements-export.txt
.venv/bin/python scripts/export_models.py
.venv/bin/python scripts/evaluate.py
.venv/bin/python scripts/benchmark_int8.py
```

The evaluation reuses `learn.dls.test_dl` and `learn.get_preds` from the [online training notebook](notebooks/Dog_Classifier_Online.ipynb). It uses the same preprocessed tensors for each graph. The original online holdout is unavailable. The 150 repository example JPEGs cover all 150 classes, with one filename-derived label per class. Their overlap with training is unknown, so accuracy figures describe these files and cannot establish generalization. The Stanford download endpoint returned HTTP 403 in the conversion environment. To evaluate new labeled photos, pass `--dataset /path/to/images --output /path/to/report.json` to `evaluate.py` and arrange images under directories named for their exact manifest labels.

| CPU path | Artifact size (MB) | Top-1 | Top-5 | Top-1 agreement | Mean / max absolute probability difference | Mean time per image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fastai / PyTorch FP32 | 103.49 | 116/150 | 145/150 | 150/150 | 0 / 0 | 13.4 ms |
| ONNX FP32 | 102.72 | 116/150 | 145/150 | 150/150 | 5.12e-9 / 2.71e-6 | 7.0 ms |
| ONNX FP16 weights, FP32 arithmetic | 51.40 | 116/150 | 145/150 | 150/150 | 6.34e-6 / 0.00343 | 6.9 ms |
| ONNX FP16 graph, FP32 input/output | 51.38 | 116/150 | 145/150 | 150/150 | 7.53e-6 / 0.00420 | 11.5 ms |

CPU runs used two threads on an AMD EPYC 9V45. fastai timing includes preprocessing with batches of 12. ONNX rows time warmed batch-one inference on prepared tensors. Both half-size variants had zero changed top predictions. With 150 paired examples, a one-sided 95% exact binomial upper bound on the disagreement rate would be about 2.0% for independent representative draws. The repository examples have unknown provenance, so they cannot verify a 99% population agreement threshold or a 0.5-percentage-point accuracy gate. [Measured CPU results](evaluation.json)

The separate INT8 experiment calibrated per-channel static QDQ on 30 examples and evaluated the other 120. It produced a 26.29 MB graph with 112/120 top-1 agreement (93.3%). It changed eight predicted breeds, scored 94/120 top-1 versus 93/120 for FP32, and matched FP32’s 116/120 top-5. The largest absolute confidence change was 21.49 percentage points. INT8 stays outside the Pages build. [INT8 results and changed predictions](benchmarks/int8-evaluation.json)

## Browser compatibility and performance

The app tries native FP16 on WebGPU when an adapter exposes `shader-f16`. It checks a known input’s logits after loading the graph and falls back on initialization or inference failure. Single-threaded WebAssembly uses the FP16-weights file, whose constant weights cast to FP32 for execution. It can fall back again to the full FP32 graph. This path works without cross-origin isolation. The native FP16 graph executed in ONNX Runtime CPU, browser WebAssembly, and ONNX Runtime Web with a Mesa software WebGPU adapter. The software WebGPU run matched the original top prediction on 14/14 examples. Eight of those examples had the closest top-two scores in the repository corpus. ONNX Runtime Web 1.22 could not initialize the full graph on the software adapter. Version 1.31.1 passed. Chromium’s SwiftShader adapter also ran the FP32 graph on WebGPU and matched all three smoke examples. Its lack of `shader-f16` made the app choose WebAssembly automatically. [Software WebGPU results](benchmarks/browser-compatibility.json)

Chromium 156 on Linux passed upload, top-five display, EXIF rotation, session reuse, IndexedDB reuse, and Pages-subpath tests. When the server returned HTTP 503 for the FP16-weights file, the app switched to FP32 and cached it. Microsoft Edge 158 and Firefox ESR 153 passed the same WebAssembly smoke checks on Linux. WebKitGTK 2.52.6 MiniBrowser also passed inference, EXIF rotation, and IndexedDB reuse with a writable browser profile. Chromium’s Pixel 5 preset passed the upload and cache checks with a mobile viewport and touch emulation. Safari on Apple hardware, Firefox on Apple Silicon, hardware WebGPU, and physical mobile devices remain unverified. [Cross-browser results](benchmarks/browser-compatibility.json) [Browser fallback results](benchmarks/browser-fallback.json)

| Chromium 156 / WebAssembly | Model read or transfer + SHA-256 | Session setup + check | Inference | Click to results |
| --- | ---: | ---: | ---: | ---: |
| First classification, empty cache | 511 ms | 1,855 ms | 124 ms | 2.76 s |
| First classification after reload | 98 ms | 716 ms | 115 ms | 1.06 s |
| Next classification with an active session | 0 ms | 0 ms | 75 ms | 0.17 s |

These are single-run measurements on Linux x86-64 with the AMD EPYC 9V45, a loopback static server, and the HTTP cache disabled. The normal model response is 51.40 MB. The standard WebAssembly runtime adds 14.85 MB before HTTP compression. A WebGPU attempt loads its separate 28.75 MB runtime. Initial transfer over the internet depends on network speed. Warm reload reused IndexedDB with no model request and still initialized a new runtime session. Storage can be evicted. Browser peak memory and deployed network performance remain unmeasured.

For the full browser comparison, all three WASM graphs matched the original learner’s top choice on 150/150 example photos, with the same 116/150 top-1 and 145/150 top-5 scores. The FP16-weights graph’s mean absolute probability difference was 6.34e-6 and the maximum was 0.00343. The corresponding differences were 1.03e-8 and 4.46e-6 for FP32, and 7.52e-6 and 0.00419 for native FP16 on WebAssembly. The full parity runs overlapped other browser checks. [Measured browser results](benchmarks/browser-evaluation.json)

```sh
DOG_TEST_BROWSER_BIN=/usr/bin/chromium DOG_TEST_EXPECT_PROVIDER=wasm npm run test:browser
DOG_TEST_BROWSER_BIN=/usr/bin/chromium DOG_TEST_FAIL_PORTABLE=1 npm run test:browser
DOG_TEST_BROWSER_BIN=/usr/bin/chromium DOG_TEST_EVALUATE=fp16Weights,fp32,fp16:wasm npm run test:browser
```

Run `npm run build` before browser tests. Point `DOG_TEST_BROWSER_BIN` at an Edge binary for Edge or set `DOG_TEST_DEVICE="Pixel 5"` with Chromium for mobile emulation. Set `DOG_TEST_BROWSER` to `firefox` or `webkit` with a matching Playwright-managed browser. To run smoke checks against a local stock-browser WebDriver such as GeckoDriver or SafariDriver, set `DOG_TEST_WEBDRIVER` to its HTTP URL, set `DOG_TEST_CAPABILITIES` to a JSON capabilities object such as `{"browserName":"safari"}`, and run `npm run test:webdriver`. On a compatible WebGPU device, `DOG_TEST_EXPECT_PROVIDER=webgpu DOG_TEST_EVALUATE=fp16` checks native FP16. Regenerate the original-learner fixtures with `.venv/bin/python scripts/make_test_fixtures.py`.

## GitHub Pages

Choose **GitHub Actions** in **Settings → Pages**. The [Pages workflow](.github/workflows/pages.yml) tests the app, builds it, and publishes `dist/` with repository-relative asset URLs whenever commits are pushed or merged into `main`. To redeploy manually, open **Deploy dog classifier to GitHub Pages** in the **Actions** tab and choose **Run workflow** on `main`. No inference service or application API credentials are required. The local build is about 255 MB with all three artifacts and 150 example photos. The largest ONNX file is 97.96 MiB, under GitHub’s 100 MiB per-file limit, and the site is under the 1 GB Pages limit. The deployed app and its runtime/model files share an origin. [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) · [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
