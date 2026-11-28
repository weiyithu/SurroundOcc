import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeArray:
    """Minimal float32 array supporting shape, indexing, repeat, and arithmetic."""

    def __init__(self, shape, dtype="float32", value=1.0):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.value = value

    def __getitem__(self, item):
        if isinstance(item, tuple):
            if item[-1] is None:
                return _FakeArray(self.shape + (1,), dtype=self.dtype, value=self.value)
            last = item[-1]
            if item[0] is Ellipsis:
                if isinstance(last, int):
                    return _FakeArray(
                        self.shape[:-1], dtype=self.dtype, value=self.value
                    )
                if isinstance(last, (list, tuple)):
                    return _FakeArray(
                        self.shape[:-1] + (len(last),),
                        dtype=self.dtype,
                        value=self.value,
                    )
        return _FakeArray(self.shape, dtype=self.dtype, value=self.value)

    def __setitem__(self, item, value):
        return None

    def __iadd__(self, other):
        return self

    def __isub__(self, other):
        return self

    def __imul__(self, other):
        return self

    def __lt__(self, other):
        return _FakeArray(self.shape, dtype="bool", value=False)

    def __gt__(self, other):
        return _FakeArray(self.shape, dtype="bool", value=False)


def _load_transform_3d():
    saved = {}

    def _set_mod(name, mod):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    try:
        import numpy as real_np
    except ImportError:
        real_np = None

    has_real_np = real_np is not None and hasattr(real_np, "ndarray")
    if has_real_np:
        np_mod = real_np
        try:
            import cv2 as real_cv2
        except ImportError:
            real_cv2 = None
    else:
        real_cv2 = None
        np_mod = types.ModuleType("numpy")
        np_mod.float32 = "float32"
        np_mod.ndarray = _FakeArray
        np_mod.newaxis = None
        np_mod.zeros = lambda shape, dtype="float32": _FakeArray(
            shape, dtype=dtype, value=0.0
        )
        np_mod.ones = lambda shape, dtype="float32": _FakeArray(
            shape, dtype=dtype, value=1.0
        )
        np_mod.repeat = lambda arr, repeats, axis=None: _FakeArray(
            arr.shape[:axis] + (arr.shape[axis] * repeats,) + arr.shape[axis + 1:],
            dtype=arr.dtype,
            value=arr.value,
        )

        rand_mod = types.ModuleType("numpy.random")
        rand_mod.randint = lambda high: 1
        rand_mod.uniform = lambda low, high: (low + high) / 2.0
        rand_mod.permutation = lambda n: [2, 1, 0] if n == 3 else list(range(n))
        np_mod.random = rand_mod
        _set_mod("numpy", np_mod)
        _set_mod("numpy.random", rand_mod)

    def _bgr2hsv(img):
        if has_real_np and real_cv2 is not None:
            return real_cv2.cvtColor(img, real_cv2.COLOR_BGR2HSV)
        if img.ndim != 3 or img.shape[2] not in (3, 4):
            scn = 1 if img.ndim == 2 else img.shape[2]
            raise RuntimeError(
                "Invalid number of channels in input image: "
                f"'VScn::contains(scn)' where 'scn' is {scn}"
            )
        return np_mod.zeros(img.shape[:2] + (3,), dtype=np_mod.float32)

    def _hsv2bgr(img):
        if has_real_np and real_cv2 is not None:
            return real_cv2.cvtColor(img, real_cv2.COLOR_HSV2BGR)
        if img.ndim != 3 or img.shape[2] != 3:
            raise RuntimeError("Invalid number of channels in HSV image")
        return np_mod.zeros(img.shape[:2] + (3,), dtype=np_mod.float32)

    mmcv_mod = types.ModuleType("mmcv")
    mmcv_mod.bgr2hsv = _bgr2hsv
    mmcv_mod.hsv2bgr = _hsv2bgr
    mmcv_parallel = types.ModuleType("mmcv.parallel")
    mmcv_parallel.DataContainer = object

    class _Registry:
        def register_module(self):
            def _wrap(cls):
                return cls

            return _wrap

    mmdet_mod = types.ModuleType("mmdet")
    mmdet_datasets = types.ModuleType("mmdet.datasets")
    mmdet_builder = types.ModuleType("mmdet.datasets.builder")
    mmdet_builder.PIPELINES = _Registry()

    try:
        from PIL import Image as _pil_image  # noqa: F401
    except ImportError:
        pil_mod = types.ModuleType("PIL")
        pil_image = types.ModuleType("PIL.Image")
        pil_mod.Image = pil_image
        _set_mod("PIL", pil_mod)
        _set_mod("PIL.Image", pil_image)

    _set_mod("mmcv", mmcv_mod)
    _set_mod("mmcv.parallel", mmcv_parallel)
    _set_mod("mmdet", mmdet_mod)
    _set_mod("mmdet.datasets", mmdet_datasets)
    _set_mod("mmdet.datasets.builder", mmdet_builder)

    module_path = (
        REPO_ROOT
        / "projects"
        / "mmdet3d_plugin"
        / "datasets"
        / "pipelines"
        / "transform_3d.py"
    )
    spec = importlib.util.spec_from_file_location(
        "surroundocc_transform_3d", module_path
    )
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig

    return mod, np_mod


class TestPhotoMetricDistortionMultiViewImage(unittest.TestCase):
    def test_handles_single_and_three_channel_images(self):
        mod, np_mod = _load_transform_3d()
        aug = mod.PhotoMetricDistortionMultiViewImage()
        for shape in [(8, 8), (8, 8, 1), (8, 8, 3)]:
            with self.subTest(shape=shape):
                img = np_mod.ones(shape, dtype=np_mod.float32)
                out = aug({"img": [img]})
                self.assertEqual(len(out["img"]), 1)
                self.assertEqual(out["img"][0].shape, (8, 8, 3))
                self.assertEqual(out["img"][0].dtype, np_mod.float32)


if __name__ == "__main__":
    unittest.main()
