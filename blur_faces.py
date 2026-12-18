#!/usr/bin/env python3
"""AI 人臉自動打碼工具：支援照片與影片，偵測到的人臉自動打上馬賽克或高斯模糊。

人臉偵測預設使用 SCRFD-10G（InsightFace）模型，對側臉、小臉、遮擋臉有高召回率；
另提供輕量的 YuNet 與兩者聯集（both）模式。全程離線處理，檔案不會上傳。
偵測預設自動使用 GPU（macOS CoreML / Windows DirectML），影片編碼可用硬體編碼器；
影片處理完成後若有 ffmpeg，會直接把原始音軌接回輸出檔。
"""

import argparse
import os
import queue
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# 在虛擬桌面 / 串流環境（如 Virtual Desktop）中，OpenCV 的 OpenCL(T-API) 可能被導向虛擬顯示卡，
# 使 cv2.resize 等運算每次呼叫都極慢。我們一律傳 numpy Mat、本來就走 CPU，關掉 OpenCL 無副作用。
try:
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

# 關閉 ONNX Runtime 內建的遙測。Microsoft 官方發行版預設開啟：macOS / Linux 版會以 1DS SDK 經 HTTPS
# 把追蹤事件送到 Microsoft，Windows 版走系統的 ETW。本工具標榜全程離線，一律關掉。
# 這個環境變數必須在 onnxruntime 載入之前設好，所以放在模組最上層。
os.environ["ORT_DISABLE_TELEMETRY"] = "1"


def _import_ort():
    """載入 onnxruntime 並關掉遙測事件（環境變數管 1DS 上傳，這個 API 管 Windows ETW 的非必要事件）。"""
    import onnxruntime as ort

    try:
        ort.disable_telemetry_events()
    except Exception:  # noqa: BLE001 — 自行編譯或很舊的版本可能沒有這個 API，不影響推論
        pass
    return ort


def process_rss_mb() -> float | None:
    """回傳目前行程的常駐記憶體（MB），best-effort、跨平台、不需 psutil；取不到回傳 None。"""
    if sys.platform == "win32":
        try:
            import ctypes
            class _PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = _PMC(); c.cb = ctypes.sizeof(_PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                return c.WorkingSetSize / (1024 * 1024)
        except Exception:
            return None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # mac: bytes；linux: KB（此為峰值）
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return None


def resource_path(rel: str) -> Path:
    """開發時相對於原始碼；PyInstaller 打包後相對於解包目錄。"""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / rel


def find_ffmpeg() -> str | None:
    """優先用系統 ffmpeg，否則用 imageio-ffmpeg 內建的靜態版本。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _subprocess_kwargs() -> dict:
    """Windows 的 GUI 程式啟動 console 子程序會閃出主控台視窗，加旗標隱藏。"""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


MODELS_DIR = resource_path("models")
SCRFD_MODEL = MODELS_DIR / "det_10g.onnx"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
HEAD_MODEL = MODELS_DIR / "crowdhuman_yolov5m.onnx"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif", ".avif"}
_FFMPEG_ONLY_IMAGE_EXTS = {".heic", ".heif", ".avif"}  # OpenCV 不支援，交給 ffmpeg 解碼；輸出改存 .jpg
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

DEVICE_CHOICES = ("auto", "cpu", "gpu")
ENCODER_CHOICES = ("auto", "software", "hardware")


# ---------------------------------------------------------------------------
# 推論裝置（onnxruntime execution provider）
# ---------------------------------------------------------------------------

# GPU provider 的嘗試順序與選項；只會用到本機 onnxruntime 有編進去的那些。
_GPU_PROVIDERS = [
    # macOS：CoreML。MLProgram + CPUAndGPU 在 M 系列實測最快、載入最短，且輸出與 CPU 完全一致；
    # ALL 會把部分層丟給 Neural Engine，這兩個模型在 ANE 上反而更慢。
    ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
    # Windows：DirectML（onnxruntime-directml），NVIDIA / AMD / Intel 含內顯都能用，不需另裝 CUDA。
    ("DmlExecutionProvider", {}),
    # 有另外裝 onnxruntime-gpu 與 CUDA 的環境。
    ("CUDAExecutionProvider", {}),
]


def _dxgi_adapters() -> list[tuple[str, int, bool]]:
    """列舉 DXGI 顯示卡，順序即 DirectML 的 device_id：(名稱, 專用顯示記憶體 MB, 是否為軟體轉譯器)。

    純 ctypes 呼叫 COM vtable（CreateDXGIFactory1 → IDXGIFactory1::EnumAdapters1 → IDXGIAdapter1::GetDesc1），
    不需額外套件。非 Windows 或任何失敗回傳空清單。
    """
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _DESC1(ctypes.Structure):
            _fields_ = [("Description", wt.WCHAR * 128), ("VendorId", wt.UINT), ("DeviceId", wt.UINT),
                        ("SubSysId", wt.UINT), ("Revision", wt.UINT),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", _LUID), ("Flags", wt.UINT)]

        class _GUID(ctypes.Structure):
            _fields_ = [("a", wt.DWORD), ("b", wt.WORD), ("c", wt.WORD), ("d", ctypes.c_ubyte * 8)]

        iid = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        def method(obj, index, restype, *argtypes):
            vtbl = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])

        enum_adapters1 = method(factory, 12, ctypes.c_long, wt.UINT, ctypes.POINTER(ctypes.c_void_p))
        out = []
        i = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum_adapters1(factory, i, ctypes.byref(adapter)) != 0:
                break
            desc = _DESC1()
            method(adapter, 10, ctypes.c_long, ctypes.POINTER(_DESC1))(adapter, ctypes.byref(desc))
            out.append((desc.Description, int(desc.DedicatedVideoMemory // (1024 * 1024)), bool(desc.Flags & 2)))
            method(adapter, 2, ctypes.c_ulong)(adapter)  # Release
            i += 1
        method(factory, 2, ctypes.c_ulong)(factory)
        return out
    except Exception:  # noqa: BLE001
        return []


_dml_choice: dict = {}


def _dml_provider_options(log) -> dict:
    """挑專用顯示記憶體最大的硬體顯示卡給 DirectML。

    DirectML 預設 device_id 0 是「主螢幕接的那張」，同時有獨顯、內顯與 Virtual Desktop 之類的虛擬顯示卡時
    可能挑到內顯或虛擬卡，症狀是「有用到 GPU 但極慢」。只算一次；列舉失敗就沿用預設。
    """
    if "opts" not in _dml_choice:
        hw = [(i, a) for i, a in enumerate(_dxgi_adapters()) if not a[2]]
        opts: dict = {}
        if hw:
            best = max(hw, key=lambda x: x[1][1])[0]
            if best != 0:
                opts = {"device_id": best}
            log("DirectML 顯示卡：" + "、".join(
                f"[{i}] {a[0]} {a[1]}MB{'（選用）' if i == best else ''}" for i, a in hw))
        _dml_choice["opts"] = opts
    return _dml_choice["opts"]


_DEVICE_LABELS = {
    "CoreMLExecutionProvider": "GPU（CoreML）",
    "DmlExecutionProvider": "GPU（DirectML）",
    "CUDAExecutionProvider": "GPU（CUDA）",
    "CPUExecutionProvider": "CPU",
}


def _static_shape_model(model_path: Path, shape: tuple[int, ...]) -> bytes | None:
    """把 ONNX 模型的動態輸入尺寸固定成 shape。

    CoreML / DirectML 需要靜態尺寸才能把整張圖交給 GPU（SCRFD 的輸入是 [1,3,?,?]，
    直接丟給 CoreML 會在 reshape 節點失敗）。輸入本來就是靜態時回傳 None，直接用原檔即可。
    """
    import onnx

    model = onnx.load(str(model_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if all(d.HasField("dim_value") for d in dims):
        return None
    for d, v in zip(dims, shape):
        d.ClearField("dim_param")
        d.dim_value = v
    del model.graph.value_info[:]  # 清掉舊的中間層形狀，讓 shape inference 依新輸入重推
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    return model.SerializeToString()


def create_session(model_path: Path, device: str, input_shape: tuple[int, ...], log=None):
    """建立 onnxruntime 推論 session，回傳 (session, provider 名稱)。

    device="auto" / "gpu" 時依序嘗試本機可用的 GPU provider；每個都先用零輸入實際推論一次
    （CoreML 的不相容要到第一次推論才會爆）。全部失敗時 auto 退回 CPU，gpu 直接報錯。
    log(str) 會收到每個 provider 的嘗試結果，方便事後判斷為什麼沒用到 GPU。
    """
    ort = _import_ort()

    log = log or (lambda *_: None)
    label = f"{model_path.name}@{input_shape[-1]}"

    def make(providers, model=None):
        so = ort.SessionOptions()
        so.log_severity_level = 3  # 關掉無害的 shape / 節點回退警告
        if any(isinstance(p, tuple) and p[0] == "DmlExecutionProvider" for p in providers):
            # DirectML 不支援 memory pattern 與平行執行，官方要求關閉
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(
            model if model is not None else str(model_path), sess_options=so, providers=providers
        )

    if device != "cpu":
        available = set(ort.get_available_providers())
        errors = []
        tried = False
        for name, opts in _GPU_PROVIDERS:
            if name not in available:
                continue
            tried = True
            if name == "DmlExecutionProvider":
                opts = {**opts, **_dml_provider_options(log)}
            try:
                t0 = time.time()
                model = _static_shape_model(model_path, input_shape)
                sess = make([(name, opts), "CPUExecutionProvider"], model)
                inp = sess.get_inputs()[0]
                sess.run(None, {inp.name: np.zeros(input_shape, dtype=np.float32)})
                log(f"{label}：使用 {_DEVICE_LABELS.get(name, name)}（初始化 {time.time() - t0:.1f}s）")
                return sess, name
            except Exception as e:  # noqa: BLE001 — 任何失敗都改試下一個 provider
                msg = f"{name}: {str(e).splitlines()[0][:160]}"
                errors.append(msg)
                log(f"⚠ {label}：GPU provider 失敗，{msg}")
        if not tried:
            log(f"⚠ 這個 onnxruntime 沒有 GPU provider（可用：{', '.join(sorted(available))}）")
        if device == "gpu":
            detail = "；".join(errors) if errors else (
                "onnxruntime 沒有可用的 GPU provider（Windows 請安裝 onnxruntime-directml）"
            )
            sys.exit(f"GPU 初始化失敗：{detail}")
        log(f"{label}：改用 CPU")
    return make(["CPUExecutionProvider"]), "CPUExecutionProvider"


def runtime_info() -> str:
    """一行執行環境摘要（給 log 用）：onnxruntime 版本與 provider、OpenCV 版本、ffmpeg 路徑。"""
    import platform

    try:
        ort = _import_ort()

        ort_info = f"onnxruntime {ort.__version__}（{', '.join(ort.get_available_providers())}）"
    except Exception as e:  # noqa: BLE001
        ort_info = f"onnxruntime 無法載入：{e}"
    gpu_info = ""
    if sys.platform == "win32":
        # 列出顯示卡型號與驅動版本，判斷 DirectML 用的是哪張卡（雙顯卡筆電）與 VRAM 是否夠
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' (驅動 ' + $_.DriverVersion + ')' }"],
                capture_output=True, text=True, timeout=10, **_subprocess_kwargs(),
            ).stdout
            gpus = [l.strip() for l in out.splitlines() if l.strip()]
            gpu_info = f" · 顯示卡 {' / '.join(gpus) or '未知'}"
        except Exception:  # noqa: BLE001
            gpu_info = " · 顯示卡 查詢失敗"
    try:
        ocl = "關" if cv2.ocl.haveOpenCL() else "無"  # 我們主動關閉，顯示「關」代表偵測得到但已停用
    except Exception:
        ocl = "?"
    rss = process_rss_mb()
    mem = f" · 記憶體 {rss:.0f}MB" if rss else ""
    return (f"{platform.system()} {platform.release()} · Python {platform.python_version()} · "
            f"{ort_info} · OpenCV {cv2.__version__}（OpenCL {ocl}）· ffmpeg {find_ffmpeg() or '無'}{gpu_info}{mem}")


def device_label(detector) -> str:
    """回傳偵測器實際使用的運算裝置描述，例如「GPU（CoreML）」或「CPU」。"""
    if isinstance(detector, RescueDetector):
        return device_label(detector.primary)
    if isinstance(detector, UnionDetector):
        labels = {device_label(d) for d in detector.detectors}
        gpu = sorted(l for l in labels if l != "CPU")
        return gpu[0] if gpu else "CPU"
    return _DEVICE_LABELS.get(getattr(detector, "provider", "CPUExecutionProvider"), "CPU")


# ---------------------------------------------------------------------------
# 偵測器
# ---------------------------------------------------------------------------

Box = tuple[int, int, int, int]  # (x, y, w, h)


class Detection(NamedTuple):
    """一個偵測框與其分數。strong：分數達到該偵測器的正式門檻（conf）。

    偵測器另以較低的追蹤門檻（track_conf）保留「弱框」（strong=False）：單獨出現時不打碼，
    只用來延續影片中已經確立的軌跡——頭低到只剩頭頂、極端角度時模型分數會掉到 0.2-0.3，
    有前後幀的高分軌跡作保，這些弱框就能接住原本會漏掉的幀。
    """

    box: Box
    score: float
    strong: bool


def _merge_scored(dets: list[Detection]) -> list[Detection]:
    """合併高度重疊的偵測框（交集 ÷ 較小面積 > 0.5 → 外接矩形，分數取大）；強框與弱框重疊時
    只保留強框的矩形（弱框可能是紋理誤判，不讓它撐大遮蔽範圍）。

    臉框幾乎整個落在頭框內，但兩者 IoU 常在 0.4-0.6 徘徊：用 IoU 0.5 的 NMS 去重會在
    「兩框都留（再被合併成大框）」和「頭框被壓掉（只剩臉框）」之間逐幀跳動，這就是開頭部偵測
    後頭一動打碼區域忽大忽小的根因。改成包含關係判定後，同一顆頭永遠合成同一個外接框。
    """
    rects = [(d.box[0], d.box[1], d.box[0] + d.box[2], d.box[1] + d.box[3], d.score, d.strong) for d in dets]
    changed = True
    while changed:
        changed = False
        out: list = []
        for r in rects:
            for i, o in enumerate(out):
                iw = min(r[2], o[2]) - max(r[0], o[0])
                ih = min(r[3], o[3]) - max(r[1], o[1])
                smaller = min((r[2] - r[0]) * (r[3] - r[1]), (o[2] - o[0]) * (o[3] - o[1]))
                if iw > 0 and ih > 0 and smaller > 0 and iw * ih > 0.5 * smaller:
                    if r[5] != o[5]:
                        # 強框吸收弱框：保留強框的矩形，弱框不得撐大遮蔽範圍
                        keep = r if r[5] else o
                        out[i] = (*keep[:4], max(r[4], o[4]), True)
                    else:
                        out[i] = (min(r[0], o[0]), min(r[1], o[1]), max(r[2], o[2]), max(r[3], o[3]),
                                  max(r[4], o[4]), r[5])
                    changed = True
                    break
            else:
                out.append(r)
        rects = out
    return [Detection((x1, y1, x2 - x1, y2 - y1), s, st) for x1, y1, x2, y2, s, st in rects]


class _ScoredDetector:
    """共用介面：子類實作 detect_scored()，detect() 只回傳達到正式門檻的框。"""

    conf: float

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def detect(self, frame: np.ndarray) -> list[Box]:
        return [d.box for d in self.detect_scored(frame) if d.strong]


class ScrfdDetector(_ScoredDetector):
    """SCRFD-10G 偵測器（onnxruntime），高召回率，對側臉/小臉/遮擋臉表現好。"""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2
    NMS_IOU = 0.4

    def __init__(self, conf: float, det_size: int, device: str = "auto", log=None, track_conf: float | None = None):
        if not SCRFD_MODEL.exists():
            sys.exit(f"找不到模型檔 {SCRFD_MODEL}，請先下載（見 README.md）")
        self.conf = conf
        self.floor = min(conf, track_conf) if track_conf is not None else conf  # 弱框保留下限
        self.det_size = max(64, (det_size + 31) // 32 * 32)  # 需為 32 的倍數
        self.session, self.provider = create_session(
            SCRFD_MODEL, device, (1, 3, self.det_size, self.det_size), log
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._anchor_cache: dict[int, np.ndarray] = {}

    def _anchors(self, stride: int) -> np.ndarray:
        if stride not in self._anchor_cache:
            g = self.det_size // stride
            centers = np.stack(np.mgrid[:g, :g][::-1], axis=-1).astype(np.float32) * stride
            # 每個位置 2 個 anchor，與模型輸出的列順序一致
            self._anchor_cache[stride] = np.repeat(centers.reshape(-1, 2), self.NUM_ANCHORS, axis=0)
        return self._anchor_cache[stride]

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        # 等比例縮放到 det_size x det_size 畫布（右/下留黑邊）
        scale = min(self.det_size / h, self.det_size / w)
        nh, nw = int(h * scale), int(w * scale)
        canvas = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128, (self.det_size, self.det_size), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(self.output_names, {self.input_name: blob})

        all_boxes, all_scores = [], []
        for idx, stride in enumerate(self.STRIDES):
            scores = outs[idx].flatten()
            keep = scores >= self.floor
            if not keep.any():
                continue
            centers = self._anchors(stride)[keep]
            dist = outs[idx + 3][keep] * stride  # 到框四邊的距離
            x1 = centers[:, 0] - dist[:, 0]
            y1 = centers[:, 1] - dist[:, 1]
            x2 = centers[:, 0] + dist[:, 2]
            y2 = centers[:, 1] + dist[:, 3]
            boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1) / scale
            all_boxes.extend(boxes.tolist())
            all_scores.extend(scores[keep].tolist())

        if not all_boxes:
            return []
        # NMS 只會用高分框壓掉低分框，所以弱框的存在不改變達門檻框的結果
        idxs = cv2.dnn.NMSBoxes(all_boxes, all_scores, self.floor, self.NMS_IOU)
        return [Detection(tuple(int(v) for v in all_boxes[i]), all_scores[i], all_scores[i] >= self.conf)
                for i in np.array(idxs).flatten()]


class YunetDetector(_ScoredDetector):
    """YuNet 偵測器（OpenCV 內建 DNN，只能跑 CPU），輕量快速。"""

    MAX_SIDE = 1280  # 偵測時長邊縮到此尺寸以內
    provider = "CPUExecutionProvider"

    def __init__(self, conf: float, track_conf: float | None = None):
        if not YUNET_MODEL.exists():
            sys.exit(f"找不到模型檔 {YUNET_MODEL}，請先下載（見 README.md）")
        self.conf = conf
        self.floor = min(conf, track_conf) if track_conf is not None else conf
        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL), "", (320, 320), score_threshold=self.floor, nms_threshold=0.3, top_k=5000
        )

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        scale = 1.0
        det_input = frame
        if max(h, w) > self.MAX_SIDE:
            scale = self.MAX_SIDE / max(h, w)
            det_input = cv2.resize(frame, (int(w * scale), int(h * scale)))

        self.detector.setInputSize((det_input.shape[1], det_input.shape[0]))
        _, faces = self.detector.detect(det_input)
        if faces is None:
            return []
        # 每列 15 個值：x, y, w, h, 5 個關鍵點 (x, y)，最後一個是分數
        return [Detection(tuple((face[:4] / scale).astype(int)), float(face[14]), float(face[14]) >= self.conf)
                for face in faces]


class HeadDetector(_ScoredDetector):
    """YOLOv5m（CrowdHuman 頭部類別）偵測器：抓「整顆頭」，背對鏡頭、極端角度也偵測得到。

    縮小重掃（ZOOM_OUT）：CrowdHuman 的頭多在幾十到一百多像素，特寫時整顆頭佔滿大半個 640 畫布
    就超出模型見過的尺度——低頭到只剩頭頂的畫面實測原尺度只有 0.1-0.2 分，把畫面縮到 1/3 置中
    再掃卻有 0.24-0.52。所以整幀沒有達門檻頭框、而且追蹤需要弱框時，多掃一次縮小版；其結果一律
    視為弱框（只延續既有軌跡、不開新框），避免縮小後的軀幹、圓弧物體被當成頭而新增誤打碼。
    """

    INPUT = 640
    NMS_IOU = 0.45
    ZOOM_OUT = 3.0

    def __init__(self, conf: float, device: str = "auto", log=None, track_conf: float | None = None):
        if not HEAD_MODEL.exists():
            sys.exit(f"找不到模型檔 {HEAD_MODEL}，請先下載（見 README.md）")
        self.session, self.provider = create_session(HEAD_MODEL, device, (1, 3, self.INPUT, self.INPUT), log)
        self.input_name = self.session.get_inputs()[0].name
        self.conf = conf
        self.floor = min(conf, track_conf) if track_conf is not None else conf

    def _run(self, frame: np.ndarray, zoom: float = 1.0) -> list[Detection]:
        """跑一次推論。zoom=1 時畫面靠左上貼滿畫布；zoom>1 時縮成 1/zoom 置中（四周灰底）。"""
        h, w = frame.shape[:2]
        scale = min(self.INPUT / h, self.INPUT / w) / zoom
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        oy, ox = ((self.INPUT - nh) // 2, (self.INPUT - nw) // 2) if zoom > 1 else (0, 0)
        canvas = np.full((self.INPUT, self.INPUT, 3), 114, dtype=np.uint8)
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_AREA if zoom > 1 else cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(
            canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        ) / 255.0

        # 輸出 (25200, 7)：cx, cy, w, h, objectness, person 分數, head 分數
        out = self.session.run(None, {self.input_name: blob})[0][0]
        scores = out[:, 4] * out[:, 6]  # 只取 head 類別
        keep = scores >= self.floor
        if not keep.any():
            return []
        cx, cy, bw, bh = out[keep, 0] - ox, out[keep, 1] - oy, out[keep, 2], out[keep, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1) / scale
        kept_scores = scores[keep].tolist()
        idxs = cv2.dnn.NMSBoxes(boxes.tolist(), kept_scores, self.floor, self.NMS_IOU)
        return [Detection(tuple(int(v) for v in boxes[i]), kept_scores[i], kept_scores[i] >= self.conf)
                for i in np.array(idxs).flatten()]

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        dets = self._run(frame)
        if self.floor < self.conf and not any(d.strong for d in dets):
            extra = [Detection(d.box, d.score, False) for d in self._run(frame, self.ZOOM_OUT)]
            if extra:
                dets = _merge_scored(dets + extra)
        return dets


class UnionDetector(_ScoredDetector):
    """聯集多個偵測器的結果（重疊框合併），追求最高召回率。

    子偵測器是各自獨立的 onnxruntime session。全部走 CPU 時 detect() 用執行緒池「同時」
    送算（session.run 與 cv2 前處理都會釋放 GIL），偵測時間從各模型相加變成最慢的那個。
    有任何 session 在 DirectML 上時一律串行：實測 DML 跨執行緒並行送算會在原生層卡死
    甚至讓行程直接崩潰（存取違規，Python 攔不到），v1.3.0 因此閃退。

    重疊框以「包含關係」合併（見 _merge_scored）而非 IoU NMS：臉框＋頭框永遠合成同一個
    外接框，不會隨 IoU 在 0.5 上下徘徊而逐幀在臉框／大框之間跳動。
    """

    def __init__(self, detectors: list):
        self.detectors = detectors
        # 各子偵測器需要的輸入長邊上限。detect() 先把原始幀縮到這個尺寸「一次」讓大家共用，
        # 4K 幀不再被每個子偵測器各自縮圖一遍（4K→1280 一次約 5-10ms，三個模型省兩次）
        self.max_side = max(
            getattr(d, "det_size", None) or getattr(d, "INPUT", None) or getattr(d, "MAX_SIDE", 1280)
            for d in detectors
        )
        cpu_only = all(
            getattr(d, "provider", "CPUExecutionProvider") == "CPUExecutionProvider" for d in detectors
        )
        self._pool = ThreadPoolExecutor(max_workers=len(detectors)) if len(detectors) > 1 and cpu_only else None
        self._parallel = self._pool is not None

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        src = frame
        if s < 1.0:
            src = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        if self._parallel:
            try:
                results = list(self._pool.map(lambda d: d.detect_scored(src), self.detectors))
            except Exception:  # noqa: BLE001 — 環境不支援並行送算：退回串行並沿用
                self._parallel = False
                results = [d.detect_scored(src) for d in self.detectors]
        else:
            results = [d.detect_scored(src) for d in self.detectors]
        dets = [d for r in results for d in r]
        if s < 1.0:
            dets = [Detection(tuple(int(v / s) for v in d.box), d.score, d.strong) for d in dets]
        return _merge_scored(dets) if dets else []


class RescueDetector(_ScoredDetector):
    """旋轉補救：主偵測器整幀沒抓到臉時，把畫面轉 90 / 270 度再用臉部模型重跑。

    專救橫躺、大角度歪斜的臉——SCRFD 對平面內旋轉約 ±30 度內穩定，躺姿、畫面橫著拍就會漏。
    旋轉重跑只用臉部模型（rescue_parts，預設同主偵測器）：頭部模型對旋轉畫面上的圓弧皮膚、
    關節、物體易給出 0.3-0.6 的誤判（實測誤打碼全部來自它），且頭部偵測本就較耐旋轉，
    正著沒抓到的頭轉了也救不回多少，排除它可把補救誤框壓到 SCRFD 本身的水準。
    命中過的旋轉方向會排到最前、一中就停：連續橫躺片段每幀只多一次偵測，而非固定兩次。
    兩個方向都落空時進入冷卻（跳過接下來 COOLDOWN 個觸發幀）：空景長片段的旋轉重跑成本
    降到 1/3，追蹤補洞的內插與前後延伸會蓋住抽樣的空隙；一命中就恢復逐幀。
    """

    ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    COOLDOWN = 2  # 落空後跳過的觸發幀數（每 3 幀試 1 次）

    def __init__(self, primary, rescue_parts: list | None = None):
        self.primary = primary
        parts = rescue_parts or [primary]
        self.rescue_det = parts[0] if len(parts) == 1 else UnionDetector(parts)
        self.order = list(self.ROTATIONS)  # 嘗試順序，最近命中的排前面
        self._skip = 0            # 冷卻中剩餘要跳過的觸發幀數
        self.triggered = 0        # 主偵測沒抓到、啟用補救的幀數
        self.rescued_frames = 0   # 補救有抓到的幀數
        self.rescued_boxes = 0    # 補救抓到的框數

    def reset(self):
        """換檔案時歸零冷卻：照片彼此獨立、新影片開頭不該繼承上一支的冷卻狀態。"""
        self._skip = 0

    @staticmethod
    def _unrotate(box, rot: int, h0: int, w0: int) -> tuple[int, int, int, int]:
        """把旋轉後影像座標的框 (x, y, w, h) 映回原圖；h0, w0 為原圖尺寸。"""
        x, y, bw, bh = box
        corners = [(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]
        if rot == 90:      # 原 (x, y) → 順時針轉後 (h0 - y, x)
            corners = [(py, h0 - px) for px, py in corners]
        elif rot == 270:   # 原 (x, y) → 逆時針轉後 (y, w0 - x)
            corners = [(w0 - py, px) for px, py in corners]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        return int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))

    def detect_scored(self, frame: np.ndarray) -> list[Detection]:
        dets = self.primary.detect_scored(frame)
        if any(d.strong for d in dets):
            return dets
        # 主偵測只剩弱框（或全空）才補救；弱框一併保留給追蹤延續用
        self.triggered += 1
        if self._skip > 0:
            self._skip -= 1
            return dets
        h0, w0 = frame.shape[:2]
        for rot in list(self.order):
            found = self.rescue_det.detect_scored(cv2.rotate(frame, self.ROTATIONS[rot]))
            strong = [d for d in found if d.strong]
            if strong:
                self.order.remove(rot)
                self.order.insert(0, rot)
                self.rescued_frames += 1
                self.rescued_boxes += len(strong)
                return dets + [Detection(self._unrotate(d.box, rot, h0, w0), d.score, d.strong) for d in found]
        self._skip = self.COOLDOWN
        return dets

    def stats(self) -> tuple[int, int, int]:
        return self.triggered, self.rescued_frames, self.rescued_boxes


def rescue_stats(detector) -> tuple[int, int, int] | None:
    """回傳補救統計 (觸發幀數, 救回幀數, 救回框數)；偵測器沒開補救時回傳 None。"""
    return detector.stats() if isinstance(detector, RescueDetector) else None


def reset_rescue(detector):
    """換檔案時重置補救冷卻；偵測器沒開補救時為 no-op。"""
    if isinstance(detector, RescueDetector):
        detector.reset()


def create_detector(args, log=None):
    """依 args 建立偵測器；log(str) 會收到各模型實際使用的裝置與 GPU 初始化失敗原因。

    - detector=scrfd / both 時預設多尺度：det-size 高於 640 會再加一道 640 掃描取聯集。SCRFD 的
      訓練畫布是 640、看過的臉最大約 500px，特寫大臉在高解析度掃描下會超出尺度而分數崩掉，
      640 那道把它補回來（實測 9 張側臉照從 5 張提升到 8 張），GPU 每幀只多約 14 ms。args.multiscale=False 停用。
    - args.head_conf（預設 0.5）：頭部模型的門檻，與人臉門檻獨立。圓弧物體（椅端、門把、燈罩）多在
      0.5 到 0.6 之間被誤判成頭，室內誤框多時可調到 0.6；真人的頭在中等尺寸下多為 0.65 以上。
    - args.rescue（預設關）：整幀沒抓到臉時，把畫面轉 90/270 度用「臉部模型」再跑一次（旋轉補救），
      不含頭部模型——頭部模型對旋轉畫面的圓弧皮膚/物體易誤判，且頭部偵測本就耐旋轉。
      救回橫躺、大角度歪斜的臉，誤框率為 SCRFD 本身的水準。
    - args.track_conf（預設 0.15）：追蹤延續門檻。各模型會把分數在此之上、未達正式門檻的「弱框」
      也回傳（Detection.strong=False），只供 StreamTracker 延續既有軌跡，單獨不打碼。
    """
    device = getattr(args, "device", "auto")
    track_conf = getattr(args, "track_conf", 0.15) if getattr(args, "track", True) else None
    parts = []
    if args.detector in ("scrfd", "both"):
        parts.append(ScrfdDetector(args.conf, args.det_size, device, log, track_conf))
        if getattr(args, "multiscale", True) and parts[-1].det_size > 640:
            parts.append(ScrfdDetector(args.conf, 640, device, log, track_conf))
    if args.detector in ("yunet", "both"):
        parts.append(YunetDetector(args.conf, track_conf))
        if log and device != "cpu" and args.detector == "yunet":
            log("YuNet 走 OpenCV DNN，只能用 CPU")
    face_parts = list(parts)  # 旋轉補救只重跑臉部模型（不含頭部），共用同一批 session
    if getattr(args, "head", False):
        parts.append(HeadDetector(getattr(args, "head_conf", 0.5), device, log, track_conf))
    det = parts[0] if len(parts) == 1 else UnionDetector(parts)
    if getattr(args, "rescue", False):
        det = RescueDetector(det, face_parts)
    return det


# ---------------------------------------------------------------------------
# 打碼
# ---------------------------------------------------------------------------

def expand_box(box, pad: float, frame_shape) -> tuple[int, int, int, int]:
    """把偵測框往外擴 pad 比例，並裁在畫面範圍內。"""
    h, w = frame_shape[:2]
    x, y, bw, bh = box
    dx, dy = int(bw * pad), int(bh * pad)
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(w, x + bw + dx)
    y2 = min(h, y + bh + dy)
    return x1, y1, x2, y2


def mosaic_block(x1, y1, x2, y2, strength: int) -> int:
    """馬賽克格子邊長（像素）：短邊 ÷ 格數，再取不大於它的 2 的冪（最小 4）。

    格子邊長若直接跟著框尺寸連續變化，框差 1px 整片格線就重新切分、每幀閃動；量化到 2 的冪後
    只有框尺寸變化約 41% 以上才會換一級。
    """
    blocks = max(3, 18 - strength * 2)  # strength 越大格子越大
    raw = max(4, min(x2 - x1, y2 - y1) // blocks)
    return 1 << (raw.bit_length() - 1)


def censor_region(frame, x1, y1, x2, y2, mode: str, strength: int, ellipse: bool):
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return

    if mode == "mosaic":
        # 格子以「畫面絕對座標」為基準切（格線落在 B 的倍數上），框往哪邊挪一兩格都只影響邊緣格，
        # 中間的格子顏色與位置不變；原本以 ROI 左上角為基準，框動 1px 整片格子就跟著位移閃動
        b = mosaic_block(x1, y1, x2, y2, strength)
        fh, fw = frame.shape[:2]
        ax1, ay1 = (x1 // b) * b, (y1 // b) * b
        ax2, ay2 = min(fw, -(-x2 // b) * b), min(fh, -(-y2 // b) * b)
        region = frame[ay1:ay2, ax1:ax2]
        nx, ny = -(-(ax2 - ax1) // b), -(-(ay2 - ay1) // b)
        small = cv2.resize(region, (nx, ny), interpolation=cv2.INTER_AREA)
        big = cv2.resize(small, (nx * b, ny * b), interpolation=cv2.INTER_NEAREST)
        censored = big[y1 - ay1:y2 - ay1, x1 - ax1:x2 - ax1]
    else:  # blur
        # kernel 跟著 ROI 尺寸走才有足夠遮蔽力，但大 ROI 直接模糊極慢（4K 滿版臉 k≈550，
        # 單框要 1.2s）；先把長邊縮到 256 再用等比例 kernel 模糊、放大回去，
        # 相對模糊程度相同（k/邊長 不變）、視覺上一樣無法辨識，只要約 3ms。
        src = roi
        scale = 256 / max(roi.shape[:2])
        if scale < 1.0:
            src = cv2.resize(
                roi, (max(1, int(roi.shape[1] * scale)), max(1, int(roi.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        k = max(5, (max(src.shape[:2]) // (12 - strength)) | 1)  # 奇數 kernel
        censored = cv2.GaussianBlur(src, (k, k), 0)
        if src is not roi:
            censored = cv2.resize(censored, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)

    if ellipse:
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        cv2.ellipse(
            mask,
            (roi.shape[1] // 2, roi.shape[0] // 2),
            (roi.shape[1] // 2, roi.shape[0] // 2),
            0, 0, 360, 255, -1,
        )
        roi[mask > 0] = censored[mask > 0]
    else:
        frame[y1:y2, x1:x2] = censored


def _merge_overlaps(rects: list) -> list:
    """迭代合併高度重疊的矩形（交集 ÷ 較小面積 > 0.5）成外接矩形。

    同一顆頭常同時有臉框＋頭框（IoU 不足 0.5，NMS 不會去重）、追蹤軌跡交接時
    也會短暫有兩條軌跡各出一框；不合併就會重複打碼，馬賽克格子錯開、出現接縫。
    兩個獨立但靠近的臉交集小，不會被合併。矩形為 (x1, y1, x2, y2)。
    """
    changed = True
    while changed:
        changed = False
        out: list = []
        for r in rects:
            for i, o in enumerate(out):
                iw = min(r[2], o[2]) - max(r[0], o[0])
                ih = min(r[3], o[3]) - max(r[1], o[1])
                smaller = min((r[2] - r[0]) * (r[3] - r[1]), (o[2] - o[0]) * (o[3] - o[1]))
                if iw > 0 and ih > 0 and smaller > 0 and iw * ih > 0.5 * smaller:
                    out[i] = (min(r[0], o[0]), min(r[1], o[1]), max(r[2], o[2]), max(r[3], o[3]))
                    changed = True
                    break
            else:
                out.append(r)
        rects = out
    return rects


def apply_boxes(frame, boxes, args):
    """把一組偵測框外擴、合併重疊後打碼到畫面上。"""
    rects = [expand_box(box, args.pad, frame.shape) for box in boxes]
    for x1, y1, x2, y2 in _merge_overlaps(rects):
        censor_region(frame, x1, y1, x2, y2, args.mode, args.strength, args.ellipse)


def process_frame(frame, detector, args, sticky_boxes: list | None = None):
    """偵測並打碼單一畫面。sticky_boxes 用於影片的跨幀補償，避免偶爾漏偵測造成閃爍。

    回傳本幀偵測到的人臉數。
    """
    boxes = detector.detect(frame)

    if sticky_boxes is not None:
        # 本幀偵測到的框保留 args.keep 幀，短暫漏偵測時仍持續遮蔽
        sticky_boxes[:] = [(b, ttl - 1) for b, ttl in sticky_boxes if ttl > 1]
        sticky_boxes.extend((b, args.keep) for b in boxes)
        draw_boxes = [b for b, _ in sticky_boxes]
    else:
        draw_boxes = boxes

    apply_boxes(frame, draw_boxes, args)
    return len(boxes)


# ---------------------------------------------------------------------------
# 影片追蹤補洞（線上版）
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class StreamTracker:
    """線上版「追蹤補洞」：逐幀送進畫面與偵測框，延遲 delay 幀後吐出遮蔽框已確定的畫面。

    同一個人跨幀以 IoU 串成軌跡；軌跡中短暫漏偵測（≤ max_gap 幀）的幀用前後幀線性內插補齊，
    軌跡起點往前、終點往後各延伸 extend 幀。結果與「全片偵測完再回頭補洞」的離線做法完全相同，
    但只需暫存 delay 幀畫面，影片只要解碼一遍。

    min_hits：一條軌跡至少要被「達門檻」偵測到幾幀才輸出（預設 2）。只出現一幀的框幾乎都是誤判
    （圓弧物體、紋理），而追蹤補洞會把它往前後各延伸 extend 幀、放大成 13 幀的馬賽克塊；真臉幾乎
    每幀都會被偵測到，不受影響。

    兩段式配對（弱框延續）：偵測結果可含分數未達正式門檻的弱框（Detection.strong=False）。先用達門檻
    的框配對既有軌跡，沒配到的軌跡再用弱框接續；弱框不能開新軌跡、也不計入 hits。頭低到只剩頭頂、
    轉到極端角度時模型分數會掉到 0.2-0.3 而漏幀，靠前後幀的高分軌跡作保就能接住，而弱框單獨出現時
    （紋理、圓弧物體）不會產生任何打碼。

    平滑（smooth）：輸出框 = 同一軌跡前後 ±smooth 幀偵測框「位移補償後」的聯集。每幀偵測框都有
    ±1-2% 的抖動、臉框／頭框某些幀只剩其一，直接輸出會讓打碼區域忽大忽小。單純取窗內聯集在頭
    移動時會拖出一條長影；單純「最大尺寸＋當幀中心」中心仍跟著抖。這裡先算每幀的平滑中心
    （窗內中心的中位數），把窗內每個框平移到「當幀平滑中心 − 該幀平滑中心」的位置後再取聯集：
    靜止時等於窗內聯集（極值很少變）、移動時各框對齊不拖影、臉框與頭框的形狀差仍被同時蓋住，
    且一定包含當幀偵測框。輸出已延遲 delay 幀，往後看 smooth 幀不需額外緩衝。
    最後加一層逐邊死區：以上一幀輸出為基準，每邊向外只擴到剛好蓋住當幀偵測框、向內只縮到離
    新平滑框 HYSTERESIS（5%）以內——靜止時打碼區域完全不動（只在出現新極值時外擴幾個像素），
    移動時前緣跟偵測框、後緣跟平滑框平順移動，不會整個框重算而跳動。
    """

    HYSTERESIS = 0.05  # 死區：輸出框每邊與新平滑框相差不到此比例（取短邊）就沿用上一幀

    def __init__(self, iou_thresh: float = 0.3, max_gap: int = 15, extend: int = 6, min_hits: int = 2,
                 smooth: int = 6):
        self.iou_thresh = iou_thresh
        self.max_gap = max_gap
        self.extend = extend
        self.min_hits = max(1, min_hits)
        self.smooth = max(0, smooth)
        # 內插最多回頭改 max_gap-1 幀、起點延伸最多回頭 extend 幀；一條軌跡要等 max_gap 幀沒續接
        # 才能確定結束（終點延伸），所以延遲 max_gap+1 幀後該幀的框就全部確定了。
        # 有最少命中數要求時，起點往前延伸到幀 e 的軌跡最晚在 e+extend 才首次出現、再 max_gap 幀
        # 才知道有沒有第二次偵測，所以要多等 extend 幀。
        self.delay = max_gap + 1 + (extend if self.min_hits > 1 else 0)
        # 軌跡：{"boxes": {幀號: box}（偵測到的幀，含弱框，幀號遞增插入）, "last": 最後偵測到的幀號,
        #        "hits": 達門檻的偵測次數}
        self.tracks: list[dict] = []
        self.pending: deque = deque()       # 尚未輸出的 (幀號, 畫面)
        self.boxes: dict[int, list] = {}    # 幀號 -> [(軌跡, 框)]（偵測 + 內插 + 起點延伸），輸出時依 hits 過濾
        self.idx = 0

    @staticmethod
    def _as_dets(detections: list) -> list[Detection]:
        """相容舊呼叫：純 box 視為達門檻的偵測。"""
        return [d if isinstance(d, Detection) else Detection(tuple(d), 1.0, True) for d in detections]

    def _match(self, idx: int, active: list, cands: list, frame_boxes: list, strong: bool):
        """把候選框貪婪地（IoU 由大到小）配給軌跡；回傳配到的軌跡集合。"""
        pairs = sorted(
            ((_iou(t["boxes"][t["last"]], d.box), ti, bi)
             for ti, t in enumerate(active) for bi, d in enumerate(cands)),
            reverse=True,
        )
        used_t, used_b = set(), set()
        for iou_v, ti, bi in pairs:
            if iou_v < self.iou_thresh:
                break
            if ti in used_t or bi in used_b:
                continue
            t, box = active[ti], cands[bi].box
            a, box_a = t["last"], t["boxes"][t["last"]]
            for i in range(a + 1, idx):  # 漏偵測的幀：線性內插
                w = (i - a) / (idx - a)
                self.boxes[i].append((t, tuple(
                    int(round(pa * (1 - w) + pb * w)) for pa, pb in zip(box_a, box)
                )))
            t["boxes"][idx] = box
            t["last"] = idx
            if strong:
                t["hits"] += 1
            frame_boxes.append((t, box))
            used_t.add(ti)
            used_b.add(bi)
        return {id(active[ti]) for ti in used_t}, used_b

    def push(self, frame: np.ndarray, detections: list) -> list[tuple[np.ndarray, list]]:
        """送入一幀與其偵測（Detection 或純 box），回傳此時已確定、可輸出的 [(畫面, 遮蔽框), ...]。"""
        idx = self.idx
        self.idx += 1
        self.pending.append((idx, frame))
        frame_boxes = self.boxes.setdefault(idx, [])
        dets = self._as_dets(detections)
        strong = [d for d in dets if d.strong]
        weak = [d for d in dets if not d.strong]

        active = [t for t in self.tracks if idx - t["last"] <= self.max_gap]
        matched, used_b = self._match(idx, active, strong, frame_boxes, strong=True)
        if weak:  # 第二段：沒被達門檻框接上的軌跡，用弱框延續
            rest = [t for t in active if id(t) not in matched]
            self._match(idx, rest, weak, frame_boxes, strong=False)
        for bi, d in enumerate(strong):  # 只有達門檻的框能開新軌跡
            if bi in used_b:
                continue
            t = {"boxes": {idx: d.box}, "last": idx, "hits": 1}
            self.tracks.append(t)
            frame_boxes.append((t, d.box))
            for i in range(max(0, idx - self.extend), idx):  # 軌跡起點往前延伸
                self.boxes[i].append((t, d.box))

        out = self._emit(idx - self.delay)
        # 已結束且終點延伸也輸出完的軌跡可以丟掉
        self.tracks = [t for t in self.tracks if idx - t["last"] <= self.delay + self.extend]
        # 已輸出且平滑窗也用不到的舊偵測框釋放掉，長軌跡的字典才不會無限長大（保留 last）。
        # 平滑要算窗內每一幀各自的平滑中心，往回看到 2*smooth
        cutoff = idx - self.delay - 2 * self.smooth
        for t in self.tracks:
            bx = t["boxes"]
            while len(bx) > 1:
                k = next(iter(bx))
                if k >= cutoff:
                    break
                del bx[k]
        return out

    def flush(self) -> list[tuple[np.ndarray, list]]:
        """影片結束：輸出所有還在緩衝的畫面。"""
        return self._emit(self.idx - 1)

    def _center(self, bx: dict, f: int) -> tuple[float, float]:
        """幀 f 的平滑中心：f ± smooth 幀內偵測框中心的（逐座標）中位數。"""
        xs, ys = [], []
        for g, b in bx.items():
            if abs(g - f) <= self.smooth:
                xs.append(b[0] + b[2] / 2)
                ys.append(b[1] + b[3] / 2)
        xs.sort()
        ys.sort()
        return xs[len(xs) // 2], ys[len(ys) // 2]

    def _smoothed(self, t: dict, e: int, box) -> tuple:
        """位移補償聯集：窗內每個偵測框平移到當幀的平滑中心後取聯集（見類別說明）。"""
        if self.smooth <= 0:
            return box
        bx = t["boxes"]
        win = [(f, b) for f, b in bx.items() if abs(f - e) <= self.smooth]
        if not win:
            return box
        cx, cy = self._center(bx, e)
        x1, y1, x2, y2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
        for f, b in win:
            fx, fy = self._center(bx, f)
            dx, dy = cx - fx, cy - fy
            x1 = min(x1, b[0] + dx)
            y1 = min(y1, b[1] + dy)
            x2 = max(x2, b[0] + b[2] + dx)
            y2 = max(y2, b[1] + b[3] + dy)
        x1, y1 = int(round(x1)), int(round(y1))
        out = (x1, y1, int(round(x2)) - x1, int(round(y2)) - y1)
        prev = t.get("out")
        if prev is None:
            t["out"] = out
            return out
        # 逐邊死區：每一邊以上一幀輸出為基準，向外只擴到剛好蓋住當幀偵測框（隱私不打折），
        # 向內只縮到離新平滑框 HYSTERESIS 以內。靜止時只有出現新極值才外擴幾個像素、其餘完全不動；
        # 移動時前緣跟著偵測框、後緣跟著平滑框平順移動，沒有「整個框重算」造成的跳動
        slack = max(2, int(round(self.HYSTERESIS * min(out[2], out[3]))))
        px1, py1, px2, py2 = prev[0], prev[1], prev[0] + prev[2], prev[1] + prev[3]
        bx1, by1, bx2, by2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
        ox1, oy1, ox2, oy2 = out[0], out[1], out[0] + out[2], out[1] + out[3]
        nx1 = max(min(px1, bx1), ox1 - slack)
        ny1 = max(min(py1, by1), oy1 - slack)
        nx2 = min(max(px2, bx2), ox2 + slack)
        ny2 = min(max(py2, by2), oy2 + slack)
        out = (nx1, ny1, nx2 - nx1, ny2 - ny1)
        t["out"] = out
        return out

    def _emit(self, upto: int) -> list[tuple[np.ndarray, list]]:
        out = []
        while self.pending and self.pending[0][0] <= upto:
            e, frame = self.pending.popleft()
            boxes = [self._smoothed(t, e, b) for t, b in self.boxes.pop(e, []) if t["hits"] >= self.min_hits]
            for t in self.tracks:  # 已結束軌跡的終點往後延伸
                a = t["last"]
                if a < e <= a + self.extend and t["hits"] >= self.min_hits:
                    boxes.append(self._smoothed(t, e, t["boxes"][a]))
            out.append((frame, boxes))
        return out


# ---------------------------------------------------------------------------
# 照片
# ---------------------------------------------------------------------------

def _imread_ffmpeg(path: Path):
    """OpenCV 不支援的格式（iPhone 的 HEIC/HEIF、AVIF）交給 ffmpeg 解成 PNG 再讀；沒有 ffmpeg 或不支援回傳 None。"""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    try:
        r = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, timeout=60, **_subprocess_kwargs(),
        )
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)


def _imread(path: Path):
    """讀圖：cv2.imread 在 Windows 上讀不到含中文等非 ASCII 字元的路徑，改用 imdecode；
    OpenCV 解不開的格式再退到 ffmpeg。"""
    img = None
    if path.suffix.lower() not in _FFMPEG_ONLY_IMAGE_EXTS:
        try:
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            img = None
    return img if img is not None else _imread_ffmpeg(path)


def _part_path(path: Path) -> Path:
    """輸出先寫到同目錄的暫存名（x_blurred.part.mp4），完成才改名：中途閃退不會留下看似完整的半成品。"""
    return path.with_name(f"{path.stem}.part{path.suffix}")


def _imwrite(path: Path, img: np.ndarray) -> bool:
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        return False
    tmp = _part_path(path)
    buf.tofile(str(tmp))
    tmp.replace(path)
    return True


def process_image(path: Path, out_path: Path, detector, args, log=print, report: dict | None = None):
    """處理單張照片，回傳偵測到的人臉數；失敗回傳 None。

    report（可選）會寫入 reason（失敗原因）與 detector_failed（偵測器本身出錯，呼叫端應重建）。
    """
    report = report if report is not None else {}
    img = _imread(path)
    if img is None:
        report["reason"] = "無法讀取圖片"
        log(f"⚠ 無法讀取圖片：{path}")
        return None
    reset_rescue(detector)  # 照片彼此獨立，不繼承前一檔的補救冷卻
    t0 = time.time()
    before = rescue_stats(detector)
    try:
        n = process_frame(img, detector, args)
    except Exception as e:  # noqa: BLE001 — 偵測器（GPU 裝置遺失等）出錯：標記讓呼叫端重建
        report["reason"] = f"偵測失敗：{e}"
        report["detector_failed"] = True
        log(f"⚠ 無法處理 {path.name}：偵測失敗：{e}")
        return None
    try:
        ok = _imwrite(out_path, img)
    except Exception as e:  # noqa: BLE001
        ok = False
        log(f"⚠ 寫出圖片失敗：{e}")
    if not ok:
        report["reason"] = "無法寫出圖片"
        log(f"⚠ 無法寫出圖片：{out_path}")
        return None
    after = rescue_stats(detector)
    note = "，旋轉補救" if before and after and after[1] > before[1] else ""
    log(f"✓ {path.name} → {out_path.name}（{img.shape[1]}x{img.shape[0]}，偵測到 {n} 張人臉{note}，{time.time() - t0:.2f}s）")
    return n


# ---------------------------------------------------------------------------
# 影片編碼
# ---------------------------------------------------------------------------

_SOFTWARE_ENCODER = ("libx264", ["-preset", "medium", "-crf", "20"])

# 各平台硬體編碼器（依優先順序）與畫質參數，畫質設定約略對齊 libx264 crf 20
_HW_ENCODERS = {
    "darwin": [("h264_videotoolbox", ["-q:v", "65"])],
    "win32": [
        ("h264_nvenc", ["-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"]),
        ("h264_qsv", ["-global_quality", "23"]),
        ("h264_amf", ["-rc", "cqp", "-qp_i", "22", "-qp_p", "24"]),
    ],
    "linux": [
        ("h264_nvenc", ["-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"]),
        ("h264_qsv", ["-global_quality", "23"]),
    ],
}
_encoder_cache: dict[str, tuple[str, list[str]]] = {}


def _probe_encoder(ffmpeg: str, name: str, opts: list[str]) -> bool:
    """實際試編一小段黑畫面：ffmpeg 有編進某個硬體編碼器，不代表這台機器有對應硬體。"""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=black:s=256x256:r=30:d=0.2",
        "-c:v", name, *opts, "-pix_fmt", "yuv420p", "-f", "null", "-",
    ]
    try:
        return subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, **_subprocess_kwargs()
        ).returncode == 0
    except Exception:
        return False


def pick_encoder(mode: str = "auto") -> tuple[str, list[str]]:
    """選擇影片編碼器，回傳 (編碼器名稱, 額外參數)。

    auto：有可用的硬體編碼器就用，否則 libx264；software：一律 libx264；
    hardware：沒有可用的硬體編碼器就報錯。探測結果會快取，每個程序只試一次。
    """
    if mode == "software":
        return _SOFTWARE_ENCODER
    if mode not in _encoder_cache:
        ffmpeg = find_ffmpeg()
        found = None
        if ffmpeg:
            for name, opts in _HW_ENCODERS.get(sys.platform, []):
                if _probe_encoder(ffmpeg, name, opts):
                    found = (name, opts)
                    break
        if found is None and mode == "hardware":
            sys.exit("找不到可用的硬體編碼器（需要 ffmpeg 與支援的 GPU / 媒體引擎），可改用 --encoder auto")
        _encoder_cache[mode] = found or _SOFTWARE_ENCODER
    return _encoder_cache[mode]


def _probe_audio_codec(ffmpeg: str, path: Path) -> str | None:
    """回傳來源第一條音軌的編碼名稱（aac、pcm_s16le…），沒有音軌或探測失敗回傳 None。"""
    try:
        err = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30, **_subprocess_kwargs(),
        ).stderr
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"Audio: (\w+)", err)
    return m.group(1).lower() if m else None


class _FfmpegWriter:
    """把 BGR 畫面經 stdin 送給 ffmpeg，一次完成編碼與原始音軌合併（不經中間檔、不重複壓縮）。

    audio_codec="copy" 時音軌原樣複製（來源已是 AAC），否則重壓成 AAC。
    """

    def __init__(self, ffmpeg: str, out_path: Path, original: Path, fps: float,
                 size: tuple[int, int], encoder: tuple[str, list[str]], audio_codec: str = "aac"):
        w, h = size
        self.encoder, opts = encoder
        self._err = tempfile.TemporaryFile()
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", f"{fps:.6f}",
            "-i", "pipe:0",
            "-i", str(original),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", self.encoder, *opts,
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",  # H.264 yuv420p 需要偶數邊長
            "-pix_fmt", "yuv420p",
            "-c:a", audio_codec, "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err, **_subprocess_kwargs()
        )

    def write(self, frame: np.ndarray):
        self.write_raw(frame.tobytes())

    def write_raw(self, raw: bytes):
        self.proc.stdin.write(raw)  # ffmpeg 掛掉時會丟 BrokenPipeError

    def close(self, abort: bool = False, cancel=None, timeout: float = 600.0) -> str | None:
        """結束編碼並回傳 ffmpeg 的錯誤訊息（成功為 None）。

        abort=True 直接中止。否則等 ffmpeg 收尾（faststart 會把整個檔重寫一遍，4K 長片要幾十秒），
        期間 cancel() 為真或超過 timeout 秒就強制結束——ffmpeg 卡死時不會讓整個程式停在「收尾」。
        """
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if abort:
            self.proc.terminate()
        deadline = time.time() + timeout
        forced = None
        while True:
            try:
                rc = self.proc.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                if time.time() > deadline:
                    forced = f"ffmpeg 收尾超過 {timeout:.0f} 秒沒有結束，已強制中止"
                elif cancel is not None and cancel():
                    forced = "使用者取消"
                else:
                    continue
                self.proc.terminate()
                try:
                    rc = self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    rc = self.proc.wait()
                break
        self._err.seek(0)
        msg = self._err.read().decode(errors="replace").strip()
        self._err.close()
        if rc == 0 and forced is None:
            return None
        return forced or msg or f"ffmpeg 結束碼 {rc}"


class _Cv2Writer:
    """沒有 ffmpeg 時的備援：OpenCV 直接輸出 mp4v，無音軌。"""

    encoder = "mp4v（OpenCV，無音軌）"

    def __init__(self, out_path: Path, fps: float, size: tuple[int, int]):
        self.writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray):
        self.writer.write(frame)

    def close(self, abort: bool = False) -> str | None:
        self.writer.release()
        return None


# ---------------------------------------------------------------------------
# 影片處理
# ---------------------------------------------------------------------------

# 各處理階段的中文標籤（供心跳回報「目前卡在哪一步」）
PHASES = {
    "decode": "解碼", "detect": "偵測", "track": "追蹤補洞",
    "censor": "打碼", "write": "編碼寫入", "finalize": "收尾（等 ffmpeg 完成編碼）", "done": "完成",
}


class _Heartbeat:
    """背景執行緒：定期回報處理進度，並在長時間沒有進展時指出卡在哪個階段。

    stats 由管線各執行緒更新：frames_read（已解碼）、written（已輸出）、t_advance（最後一次
    有進展的時刻）、_q_dec / _q_out（管線佇列，滿了代表下游追不上，用來判斷瓶頸）。
    任一階段卡死（壞幀、DirectML 卡住、ffmpeg 沒反應）時 t_advance 停止推進，
    這個執行緒仍會印出「已 Xs 沒有進展，可能卡在【某階段】」與佇列狀態。
    """

    def __init__(self, log, stats: dict, total: int, interval: float = 15.0, stall_after: float = 20.0):
        self.log = log
        self.stats = stats
        self.total = total
        self.interval = interval
        self.stall_after = stall_after
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=3)
        return False

    def _stage_shares(self, elapsed: float) -> str:
        """累計各階段耗時佔比（取前三名、≥5% 才列），處理中就能看出瓶頸在哪個階段。"""
        pairs = [("解碼", "t_decode"), ("偵測", "t_detect"), ("追蹤", "t_track"),
                 ("打碼", "t_censor"), ("轉bytes", "t_tobytes"), ("送編碼", "t_pipe")]
        seg = sorted(((zh, self.stats.get(k, 0.0) / elapsed) for zh, k in pairs),
                     key=lambda p: p[1], reverse=True)
        top = [f"{zh} {v:.0%}" for zh, v in seg[:3] if v >= 0.05]
        return f"，累計 {'、'.join(top)}" if top else ""

    def _where(self) -> str:
        """判斷目前在忙／卡住的階段。管線模式看佇列狀態（滿＝下游追不上），否則退回 phase 標籤。"""
        phase = self.stats.get("phase")
        if phase in ("finalize", "done"):
            return PHASES[phase]
        qd, qo = self.stats.get("_q_dec"), self.stats.get("_q_out")
        if qd is None or qo is None:
            return PHASES.get(phase, phase or "?")
        if qo.full():
            return PHASES["write"]   # 輸出佇列滿：編碼寫入跟不上
        if qd.full():
            return PHASES["detect"]  # 解碼佇列滿：偵測跟不上
        return PHASES["decode"]      # 兩條都空：解碼供不上

    def _run(self):
        t_start = time.time()
        last_report = t_start
        last_frames = 0
        stalled = False
        while not self._stop.wait(3.0):
            now = time.time()
            frames = self.stats["frames_read"]
            written = self.stats.get("written", 0)
            where = self._where()
            since_advance = now - self.stats.get("t_advance", t_start)
            if since_advance < self.stall_after:
                stalled = False
                if now - last_report < self.interval:
                    continue
                el = now - t_start
                # last_frames / last_report 只在每次回報時一起更新，兩者的時間窗才會一致
                inst = (frames - last_frames) / (now - last_report)
                avg = frames / el if el else 0
                pct = f"{frames / self.total:.0%}" if self.total > 0 else f"{frames} 幀"
                eta = f"，剩約 {(self.total - frames) / inst:.0f}s" if self.total > 0 and inst > 0.1 else ""
                rss = process_rss_mb()
                extra = f"，本幀 {self.stats.get('last_boxes', 0)} 框"
                if self.stats.get("last_max_side"):
                    extra += f"（最大 {self.stats['last_max_side']}px）"
                extra += self._stage_shares(el)
                if rss:
                    extra += f"，記憶體 {rss:.0f}MB"
                self.log(f"⏳ 進度 {pct}（解碼 {frames}、輸出 {written} 幀，即時 {inst:.1f} fps、"
                         f"平均 {avg:.1f} fps，瓶頸【{where}】{extra}{eta}）")
            elif not stalled or now - last_report >= self.interval:
                # 一進入卡住狀態立刻警告，之後每 interval 秒重複一次（原本每 3 秒洗版）
                qd, qo = self.stats.get("_q_dec"), self.stats.get("_q_out")
                qinfo = (f"，佇列 {qd.qsize()}/{qd.maxsize}·{qo.qsize()}/{qo.maxsize}"
                         if qd is not None and qo is not None else "")
                self.log(f"⚠ 已 {since_advance:.0f} 秒沒有進展，可能卡在【{where}】"
                         f"（解碼 {frames}" + (f"/{self.total}" if self.total > 0 else "") +
                         f" 幀、輸出 {written} 幀{qinfo}）")
                stalled = True
            else:
                continue
            last_report = now
            last_frames = frames


def _open_video(path: Path, log, hw: bool = True):
    """開啟影片，優先用 FFmpeg 後端的硬體加速解碼（NVDEC / D3D11 / QSV，由 FFmpeg 自選）。

    先開一次並試讀第一幀確認可用，再重開一次從頭讀；試讀失敗（驅動或格式不支援）
    就退回預設開法。VIDEO_ACCELERATION_ANY 本身允許 FFmpeg 內部退回軟解，這裡的
    失敗處理只是保險。hw=False 直接用軟體解碼（硬體解碼中途斷掉時的重跑）。
    """
    if not hw:
        log("解碼：軟體解碼")
        return cv2.VideoCapture(str(path))
    if hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
        try:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            if ok:
                cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
                if cap.isOpened():
                    log("解碼：FFmpeg 硬體加速優先（不支援的格式由 FFmpeg 自動退回軟解）")
                    return cap
                cap.release()
        except Exception:  # noqa: BLE001 — 任何失敗都退回預設開法
            pass
    return cv2.VideoCapture(str(path))


_RETRY = object()     # _process_video_once 的回傳哨兵：這個編碼器失敗，請換下一個重跑
_RETRY_SW = object()  # 硬體解碼提前結束，請改軟體解碼重跑


def _truncated(frames_read: int, total: int) -> bool:
    """解碼幀數明顯少於容器宣告的總幀數（容器常多算 1-2 幀，給 0.5% 容忍）。"""
    return total > 0 and total - frames_read > max(2, int(total * 0.005))


def _process_video_once(path, out_path, detector, args, sink: str, encoder, ffmpeg, log, progress, cancel,
                        hw_decode: bool, report: dict):
    cap = _open_video(path, log, hw=hw_decode)
    if not cap.isOpened():
        report["reason"] = "無法開啟影片"
        log(f"⚠ 無法開啟影片：{path}")
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # 先印影片基本資訊，變慢時一眼看出是不是解析度太高（直式影片帶旋轉 metadata 時寬高可能對調）
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = f"（約 {total / fps:.0f}s）" if total > 0 and fps > 0 else ""
    log(f"▶ {path.name}：{w0}x{h0}，{fps:.0f} fps，共 {total} 幀{dur}")
    stats = {"frames_read": 0, "written": 0, "faces": 0, "covered": 0, "cancelled": False,
             "t_decode": 0.0, "t_detect": 0.0, "t_track": 0.0, "t_censor": 0.0,
             "t_tobytes": 0.0, "t_pipe": 0.0, "phase": None, "t_advance": time.time(),
             "last_boxes": 0, "max_boxes": 0, "last_max_side": 0, "pos_ms": 0.0}
    reset_rescue(detector)  # 新影片不繼承上一檔的補救冷卻
    rescue_before = rescue_stats(detector)
    t_start = time.time()
    # 來源音軌已是 AAC 就原樣複製，少一次有損壓縮也少一個失敗點
    audio_codec = "copy" if sink == "ffmpeg" and _probe_audio_codec(ffmpeg, path) == "aac" else "aac"

    def report_progress(done: int):
        if progress is not None:  # GUI 進度條；CLI 進度改由 _Heartbeat 統一回報
            progress(done, total)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = _part_path(out_path)  # 先寫暫存名，成功才改名成正式輸出

    # --- 三段式管線：解碼 → 偵測+追蹤 → 打碼+編碼，各在自己的執行緒重疊執行 ---
    # cap.read / onnxruntime session.run / cv2 運算都會釋放 GIL，執行緒化是真併行；
    # 原本單執行緒串行時各階段互等，CPU 與 GPU 都吃不滿。佇列刻意小（4K 幀約 24MB），
    # 佔記憶體有限、滿了自然形成背壓；哪條佇列滿也讓心跳能指出瓶頸在哪一段。
    q_dec: queue.Queue = queue.Queue(maxsize=4)   # 解碼 → 偵測
    q_out: queue.Queue = queue.Queue(maxsize=4)   # 追蹤輸出（幀+框）→ 打碼+編碼
    stats["_q_dec"], stats["_q_out"] = q_dec, q_out
    stop = threading.Event()
    fail: dict[str, str] = {}
    writer_box: dict = {}

    def _put(q, item) -> bool:
        """帶背壓的 put：佇列滿就等，任一階段失敗（stop）立即放棄。"""
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _get(q):
        while not stop.is_set():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                continue
        return None  # 停止時視同資料結束

    def decode_loop():
        try:
            while True:
                if cancel is not None and cancel():
                    stats["cancelled"] = True
                    break
                t0 = time.time()
                ok, frame = cap.read()
                stats["t_decode"] += time.time() - t0
                if not ok:
                    break
                stats["frames_read"] += 1
                stats["pos_ms"] = cap.get(cv2.CAP_PROP_POS_MSEC)  # 最後一幀的時間戳，結尾用來檢查可變幀率
                stats["t_advance"] = time.time()
                report_progress(stats["frames_read"])
                if not _put(q_dec, frame):
                    return
        except Exception as e:  # noqa: BLE001
            fail["decode"] = f"解碼失敗：{e}"
            stop.set()
        finally:
            _put(q_dec, None)

    def detect_loop():
        """跑在呼叫者執行緒：偵測器與建立它的執行緒相同，GUI 跨輪沿用行為不變。"""
        tracker = (StreamTracker(min_hits=getattr(args, "min_hits", 2), smooth=getattr(args, "smooth", 6))
                   if getattr(args, "track", True) else None)
        sticky: list = []
        try:
            while True:
                frame = _get(q_dec)
                if frame is None:
                    break
                t0 = time.time()
                if tracker is not None:
                    dets = detector.detect_scored(frame)  # 含弱框，供軌跡延續
                    boxes = [d.box for d in dets if d.strong]
                else:
                    boxes = detector.detect(frame)
                stats["t_detect"] += time.time() - t0
                stats["faces"] += len(boxes)
                if tracker is not None:
                    t0 = time.time()
                    emitted = tracker.push(frame, dets)
                    stats["t_track"] += time.time() - t0
                else:
                    # 逐幀模式：偵測框延續 keep 幀補空窗（原 process_frame 的 sticky 邏輯）
                    sticky[:] = [(b, ttl - 1) for b, ttl in sticky if ttl > 1]
                    sticky.extend((b, args.keep) for b in boxes)
                    emitted = [(frame, [b for b, _ in sticky])]
                for item in emitted:
                    if not _put(q_out, item):
                        return
            if tracker is not None and not stats["cancelled"] and not fail:
                for item in tracker.flush():
                    if not _put(q_out, item):
                        return
        except Exception as e:  # noqa: BLE001
            fail["detect"] = f"偵測失敗：{e}"
            stop.set()
        finally:
            _put(q_out, None)

    def write_loop():
        try:
            while True:
                item = _get(q_out)
                if item is None:
                    break
                frame, boxes = item
                stats["covered"] += len(boxes)
                stats["last_boxes"] = len(boxes)
                stats["last_max_side"] = max((max(b[2], b[3]) for b in boxes), default=0)
                stats["max_boxes"] = max(stats["max_boxes"], len(boxes))
                t0 = time.time()
                apply_boxes(frame, boxes, args)
                stats["t_censor"] += time.time() - t0
                if "writer" not in writer_box:
                    # 直式手機影片帶旋轉 metadata 時 CAP_PROP 的寬高可能與實際幀不符，以第一幀實際尺寸為準
                    h, w = frame.shape[:2]
                    writer_box["size"] = (w, h)
                    writer_box["writer"] = (
                        _FfmpegWriter(ffmpeg, tmp_out, path, fps, (w, h), encoder, audio_codec)
                        if sink == "ffmpeg" else _Cv2Writer(tmp_out, fps, (w, h))
                    )
                if sink == "ffmpeg":
                    t0 = time.time()
                    raw = frame.tobytes()                  # BGR → bytes：純 CPU / 記憶體頻寬
                    stats["t_tobytes"] += time.time() - t0
                    t0 = time.time()
                    writer_box["writer"].write_raw(raw)    # 卡在這裡代表編碼器跟不上（背壓）
                    stats["t_pipe"] += time.time() - t0
                else:
                    t0 = time.time()
                    writer_box["writer"].write(frame)
                    stats["t_pipe"] += time.time() - t0
                stats["written"] += 1
                stats["t_advance"] = time.time()
        except Exception as e:  # noqa: BLE001 — 常見為 ffmpeg 中途掛掉的 BrokenPipeError
            fail["write"] = str(e)
            stop.set()

    writer = None
    t_finalize = 0.0
    with _Heartbeat(log, stats, total):
        threads = [threading.Thread(target=decode_loop, daemon=True),
                   threading.Thread(target=write_loop, daemon=True)]
        for t in threads:
            t.start()
        detect_loop()
        for t in threads:
            t.join()
        cap.release()
        stats["phase"] = "finalize"
        writer = writer_box.get("writer")
        writer_err = None
        if writer is not None:
            _t = time.time()
            writer_err = writer.close(abort=stats["cancelled"] or bool(fail), cancel=cancel)
            t_finalize = time.time() - _t
            if not stats["cancelled"] and cancel is not None and cancel():
                stats["cancelled"] = True  # 收尾期間被取消
    stats["phase"] = "done"
    written = stats["written"]
    frames_read = stats["frames_read"]
    error = writer_err or fail.get("write")
    elapsed = max(time.time() - t_start, 1e-9)
    stats["t_write"] = stats["t_tobytes"] + stats["t_pipe"]
    # 各階段「忙碌時間」佔整體耗時的比例。管線並行後各階段重疊執行，總和可以超過 100%；
    # 佔比最高的那項就是目前的瓶頸
    timed = [("解碼", "t_decode"), ("偵測", "t_detect"), ("追蹤", "t_track"), ("打碼", "t_censor"),
             ("轉bytes", "t_tobytes"), ("送編碼", "t_pipe")]
    seg = [(zh, stats[v]) for zh, v in timed] + [("收尾", t_finalize)]
    parts = ", ".join(f"{zh} {t / elapsed:.0%}" for zh, t in seg if t / elapsed >= 0.005)

    if stats["cancelled"]:
        tmp_out.unlink(missing_ok=True)
        report["reason"] = "已取消"
        log(f"⚠ 已取消：{path.name}（已解碼 {frames_read} 幀、輸出 {written} 幀，"
            f"{elapsed:.1f}s；忙碌佔比 {parts}）")
        return None
    if fail.get("decode") or fail.get("detect"):
        # 解碼/偵測層的錯誤換編碼器也救不回來，不走 ffmpeg 重試
        tmp_out.unlink(missing_ok=True)
        report["reason"] = fail.get("decode") or fail.get("detect")
        if fail.get("detect"):
            report["detector_failed"] = True  # 偵測器（GPU 裝置遺失等）壞了，呼叫端應重建再處理下一個檔
        log(f"⚠ 無法處理 {path.name}：{report['reason']}")
        return None
    if error is not None:
        tmp_out.unlink(missing_ok=True)
        if sink == "ffmpeg":
            log(f"⚠ ffmpeg 編碼失敗（{writer.encoder if writer else encoder[0]}）：{error}")
            report["reason"] = f"編碼失敗：{error}"
            return _RETRY
        report["reason"] = f"無法輸出：{error}"
        log(f"⚠ 無法輸出 {path.name}：{error}")
        return None
    if written == 0:
        tmp_out.unlink(missing_ok=True)
        report["reason"] = "無法解碼任何畫面"
        log(f"⚠ 無法解碼任何畫面：{path.name}")
        return None
    if _truncated(frames_read, total):
        if hw_decode:
            # 硬體解碼在某些驅動 / 格式上會中途無聲停止，看起來像正常結尾：改軟體解碼整支重跑
            tmp_out.unlink(missing_ok=True)
            report["reason"] = f"硬體解碼在 {frames_read}/{total} 幀提前結束"
            log(f"⚠ 硬體解碼在 {frames_read}/{total} 幀提前結束，改用軟體解碼重跑")
            return _RETRY_SW
        log(f"⚠ 影片在 {frames_read}/{total} 幀提前結束（來源可能有損壞幀），輸出會比原片短，音軌同步截短")
    if stats["pos_ms"] and fps > 0 and frames_read > 1:
        # 固定幀率下最後一幀的時間戳應等於 (幀數-1)/fps；差太多代表來源是可變幀率或時間戳不連續，
        # 以固定 fps 重新編碼後音畫會逐漸對不上
        drift = stats["pos_ms"] / 1000.0 - (frames_read - 1) / fps
        if abs(drift) > 0.5:
            log(f"⚠ 來源時間戳與固定幀率相差 {drift:+.1f}s（可變幀率影片），輸出的音畫可能漂移")

    try:
        tmp_out.replace(out_path)
    except OSError as e:
        tmp_out.unlink(missing_ok=True)
        report["reason"] = f"無法寫入輸出檔：{e}"
        log(f"⚠ 無法寫入 {out_path.name}：{e}")
        return None

    if getattr(args, "track", True):
        detail = f"偵測 {stats['faces']} 次，追蹤補齊後遮蔽 {stats['covered']} 次"
    else:
        detail = f"累計偵測 {stats['faces']} 次人臉"
    rescue_after = rescue_stats(detector)
    if rescue_before and rescue_after and rescue_after[0] > rescue_before[0]:
        trig, rf, rb = (a - b for a, b in zip(rescue_after, rescue_before))
        detail += f"；旋轉補救觸發 {trig} 幀、救回 {rf} 幀 {rb} 框"
    avg_boxes = stats["covered"] / max(1, written)
    box_note = f"，平均 {avg_boxes:.1f} 框/幀（尖峰 {stats['max_boxes']}）" if avg_boxes >= 3 else ""
    w, h = writer_box["size"]
    audio_note = "，音軌直接複製" if audio_codec == "copy" else ""
    report.update(encoder=writer.encoder, sink=sink, audio=audio_codec, hw_decode=hw_decode)
    log(f"✓ {path.name} → {out_path.name}（{w}x{h}，共 {written} 幀，{elapsed:.1f}s ≈ {written / elapsed:.1f} fps；"
        f"忙碌佔比 {parts}{box_note}；{detail}；編碼 {writer.encoder}{audio_note}）")
    return written, stats["faces"]


def process_video(path: Path, out_path: Path, detector, args, log=print, progress=None, cancel=None,
                  report: dict | None = None):
    """處理單支影片。回傳 (幀數, 累計偵測次數)；失敗或取消回傳 None。

    progress(done, total) 回報進度；cancel() 回傳 True 時中止並清理。report（可選）會寫入失敗原因
    reason、detector_failed，成功時寫入實際用的 encoder / sink / audio / hw_decode。
    影片只解碼一遍：追蹤模式（預設）用 StreamTracker 線上補洞，args.track=False 則逐幀即時處理。
    畫面直接經 stdin 送進 ffmpeg，一次完成編碼（依 args.encoder 可用硬體編碼器）與原始音軌合併，
    不再經過中間檔重複壓縮。輸出失敗時逐級退回：硬體編碼器 → libx264 → OpenCV（無音軌）；
    硬體編碼器失敗過一次，這個程序後續影片直接用軟體編碼。硬體解碼提前結束則改軟體解碼重跑。
    """
    report = report if report is not None else {}
    ffmpeg = find_ffmpeg()
    mode = getattr(args, "encoder", "auto")
    attempts: list[tuple[str, tuple | None]] = []
    if ffmpeg:
        enc = pick_encoder(mode)
        attempts.append(("ffmpeg", enc))
        if enc != _SOFTWARE_ENCODER:
            attempts.append(("ffmpeg", _SOFTWARE_ENCODER))
    attempts.append(("cv2", None))
    hw_decode = True
    i = 0
    while i < len(attempts):
        sink, enc = attempts[i]
        result = _process_video_once(path, out_path, detector, args, sink, enc, ffmpeg, log, progress, cancel,
                                     hw_decode, report)
        if result is _RETRY_SW:
            hw_decode = False  # 同一個編碼器，改軟體解碼再跑一次（只會發生一次）
            continue
        if result is not _RETRY:
            return result
        i += 1
        if i >= len(attempts):
            break
        if attempts[i][0] == "ffmpeg":
            _encoder_cache[mode] = _SOFTWARE_ENCODER
            log(f"  （硬體編碼器 {enc[0]} 失敗，改用 libx264 重新輸出；本次執行後續影片也改用軟體編碼）")
        else:
            log("  （改用 OpenCV 重新輸出，將不含音軌）")
    return None


def default_output(path: Path, out_dir: Path | None) -> Path:
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        suffix = ".mp4"
    elif ext in _FFMPEG_ONLY_IMAGE_EXTS:
        suffix = ".jpg"  # OpenCV 寫不出 HEIC/AVIF
    else:
        suffix = path.suffix
    name = f"{path.stem}_blurred{suffix}"
    return (out_dir / name) if out_dir else path.with_name(name)


def plan_outputs(files: list[Path], out_dir: Path | None) -> list[Path]:
    """為一批檔案決定輸出路徑。不同資料夾的同名檔輸出到同一資料夾會撞名，後者加 _2、_3 序號，不互相覆蓋。"""
    used: set[str] = set()
    outs: list[Path] = []
    for p in files:
        base = default_output(p, out_dir)
        out, n = base, 2
        while str(out).lower() in used:
            out = base.with_name(f"{base.stem}_{n}{base.suffix}")
            n += 1
        used.add(str(out).lower())
        outs.append(out)
    return outs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AI 人臉自動打碼工具（照片 / 影片）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="輸入的照片、影片，或整個資料夾")
    parser.add_argument("-o", "--output", help="輸出檔案或資料夾（預設在原檔旁加 _blurred）")
    parser.add_argument("--mode", choices=["mosaic", "blur"], default="mosaic",
                        help="打碼方式：mosaic 馬賽克 / blur 高斯模糊")
    parser.add_argument("--strength", type=int, default=5, choices=range(1, 11), metavar="1-10",
                        help="打碼強度，越大越模糊")
    parser.add_argument("--detector", choices=["scrfd", "yunet", "both"], default="scrfd",
                        help="偵測器：scrfd 高準確度 / yunet 輕量快速 / both 兩者聯集（最高召回）")
    parser.add_argument("--det-size", type=int, default=1280,
                        help="SCRFD 偵測解析度；小臉多用 1280-1920，追求速度用 640")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="人臉偵測信心門檻（漏抓調低、誤抓調高）")
    parser.add_argument("--pad", type=float, default=0.15,
                        help="偵測框向外擴張比例")
    parser.add_argument("--keep", type=int, default=4,
                        help="影片中偵測框延續的幀數，用來補偵測空窗")
    parser.add_argument("--ellipse", action="store_true", help="使用橢圓形遮罩（預設矩形）")
    parser.add_argument("--head", action="store_true",
                        help="加上頭部偵測（含背對鏡頭、極端角度），遮蔽範圍從臉擴大到整顆頭")
    parser.add_argument("--head-conf", type=float, default=0.5,
                        help="頭部偵測門檻（與 --conf 獨立）；室內圓弧物體被誤當成頭時調高到 0.6")
    parser.add_argument("--no-track", dest="track", action="store_false",
                        help="停用影片追蹤補洞，改回逐幀即時處理")
    parser.add_argument("--min-hits", type=int, default=2,
                        help="影片中一條軌跡至少要被偵測到幾幀才輸出；只出現一幀的框多為誤判，設 1 停用過濾")
    parser.add_argument("--track-conf", type=float, default=0.15,
                        help="追蹤延續門檻：分數在此之上、未達 --conf/--head-conf 的弱框只用來延續既有軌跡"
                             "（頭低到只剩頭頂、極端角度時接住漏幀），單獨出現不打碼；設成與 --conf 相同即停用")
    parser.add_argument("--smooth", type=int, default=6,
                        help="追蹤框平滑：輸出框取前後 N 幀偵測框位移補償後的聯集，消除偵測抖動與臉框／頭框交替"
                             "造成的忽大忽小（移動時不拖影）；0 停用")
    parser.add_argument("--no-multiscale", dest="multiscale", action="store_false",
                        help="停用多尺度：預設 det-size 高於 640 時會再加一道 640 掃描取聯集，補特寫大臉")
    parser.add_argument("--rescue", action="store_true",
                        help="啟用旋轉補救：整幀沒抓到臉時，把畫面轉 90/270 度用臉部模型（不含頭部）再跑一次，"
                             "救回橫躺、大角度歪斜的臉；誤框率為 SCRFD 本身的水準，預設關")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="偵測運算裝置：auto 有 GPU 就用（macOS CoreML / Windows DirectML）、"
                             "不行自動退回 CPU；gpu 強制用 GPU（不可用時報錯）")
    parser.add_argument("--encoder", choices=ENCODER_CHOICES, default="auto",
                        help="影片編碼器：auto 有硬體編碼器（VideoToolbox / NVENC / QSV / AMF）就用，"
                             "否則 libx264；software 一律 libx264；hardware 強制硬體（不可用時報錯）")
    args = parser.parse_args()

    in_path = Path(args.input).expanduser()
    if not in_path.exists():
        sys.exit(f"找不到輸入：{in_path}")

    print(runtime_info())
    detector = create_detector(args, log=print)
    print(f"偵測裝置：{device_label(detector)}")

    if in_path.is_dir():
        out_dir = Path(args.output).expanduser() if args.output else in_path / "blurred"
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(
            p for p in in_path.iterdir()
            if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS and not p.name.endswith(f"_blurred{p.suffix}")
        )
        if not files:
            sys.exit("資料夾內沒有支援的照片或影片")
        print(f"共 {len(files)} 個檔案，輸出到 {out_dir}/")
        for p, out in zip(files, plan_outputs(files, out_dir)):
            if p.suffix.lower() in VIDEO_EXTS:
                process_video(p, out, detector, args)
            else:
                process_image(p, out, detector, args)
    else:
        ext = in_path.suffix.lower()
        out = Path(args.output).expanduser() if args.output else default_output(in_path, None)
        out.parent.mkdir(parents=True, exist_ok=True)
        if ext in VIDEO_EXTS:
            process_video(in_path, out, detector, args)
        elif ext in IMAGE_EXTS:
            process_image(in_path, out, detector, args)
        else:
            sys.exit(f"不支援的檔案格式：{ext}")


if __name__ == "__main__":
    main()
