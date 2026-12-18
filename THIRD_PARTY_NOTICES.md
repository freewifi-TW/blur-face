# Third-party notices

The MIT License in [`LICENSE`](LICENSE) covers only the source code written for
this project (`blur_faces.py`, `gui.py`, the tests and the build workflow).

The model files in `models/` and the third-party software bundled into the
release packages are **not** covered by it. They keep their own terms, listed
below. This list is maintained by hand as a best-effort summary; the upstream
license files are authoritative.

本專案的 MIT 授權只涵蓋自己撰寫的程式碼。`models/` 內的模型檔與發行包內含的第三方軟體各有自己的條款，列於下方；
**其中兩個模型不是開源授權，商業使用前請自行確認。**

## Model files (`models/`)

| File | Origin | Terms |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo, YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `det_10g.onnx` | SCRFD-10G detector from the InsightFace `buffalo_l` model pack ([deepinsight/insightface](https://github.com/deepinsight/insightface), downloaded from [deepghs/insightface](https://huggingface.co/deepghs/insightface)) | **Not open source.** The InsightFace code is MIT, but its README states that the pretrained models are available "for non-commercial research purposes only". |
| `crowdhuman_yolov5m.onnx` | Exported with YOLOv5 v5.0 `models/export.py` from the weights published at [MK-CUPIST/crowdhuman_yolov5m](https://huggingface.co/MK-CUPIST/crowdhuman_yolov5m) | **No license stated by the publisher.** YOLOv5 v5.0 is GPL-3.0. The weights were trained on the [CrowdHuman](https://www.crowdhuman.org/) dataset, whose terms of use limit the data to non-commercial research and educational purposes. |

`det_10g.onnx` is the default face detector and `crowdhuman_yolov5m.onnx` is used
by the optional head detection (`--head`). The YuNet detector
(`--detector yunet`, without `--head`) uses only the MIT-licensed model.

## Software bundled in the release packages

| Component | License |
|---|---|
| Python 3.12 runtime | PSF-2.0 |
| PyInstaller bootloader | GPL-2.0-or-later with the PyInstaller bootloader exception (permits bundling programs under any license) |
| PySide6, Shiboken6 and Qt 6 | LGPL-3.0-only. Used unmodified as separate shared libraries under `_internal/PySide6` and `_internal/shiboken6`, which can be replaced. Source: <https://code.qt.io/> |
| OpenCV (`opencv-python` 5.0.0.93) | Apache-2.0. Includes an FFmpeg-based video I/O library (`opencv_videoio_ffmpeg`) built under LGPL-2.1 |
| NumPy 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0. Bundles OpenBLAS (BSD-3-Clause). License texts ship in `_internal/numpy-*.dist-info/licenses` |
| ONNX Runtime (`onnxruntime-directml` 1.24.4 on Windows, `onnxruntime` 1.29.0 on macOS) | MIT |
| DirectML (`DirectML.dll`, Windows package only, shipped inside `onnxruntime-directml`) | **Not open source.** Microsoft Software License Terms for the DirectML redistributable. It is a Microsoft-signed Windows system component |
| ONNX 1.22.0 | Apache-2.0. License text ships in `_internal/onnx-*.dist-info/licenses` |
| Protocol Buffers (`protobuf`) | BSD-3-Clause |
| `ml_dtypes` | Apache-2.0 |
| `imageio-ffmpeg` 0.6.0 | BSD-2-Clause |
| FFmpeg executable shipped by `imageio-ffmpeg` (Windows package: FFmpeg 7.1 "essentials" build from <https://www.gyan.dev/ffmpeg/builds/>, with libx264 and libx265) | GPL-3.0-or-later. It is a separate program that BlurFace starts as a child process. Source: <https://ffmpeg.org/download.html> |
| OpenSSL 3 (`libcrypto`, `libssl`) | Apache-2.0 |
| Microsoft Visual C++ runtime and Universal CRT DLLs | Microsoft redistributable system libraries |

## Code signing

Only `BlurFace.exe`, which is built from this repository's source code, is ever
submitted for code signing. Third-party binaries are shipped exactly as their
upstream projects published them, with their original signatures where present.
See the "Code signing policy" section of the [README](README.md#code-signing-policy).
