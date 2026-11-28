import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeOccArray:
    """Minimal 2D float32 array stand-in for (N, 4) occupancy data."""

    def __init__(self, rows):
        self.rows = [list(r) for r in rows]
        self.shape = (len(self.rows), 4)

    def astype(self, dtype):
        return _FakeOccArray([[float(v) for v in row] for row in self.rows])

    def __getitem__(self, item):
        if isinstance(item, tuple) and item[0] is Ellipsis and item[1] == 3:
            return _FakeCol(self.rows, 3)
        if isinstance(item, list):
            return _FakeOccArray([r for r, keep in zip(self.rows, item) if keep])
        raise TypeError(f"Unsupported index: {item!r}")

    def __setitem__(self, item, value):
        if isinstance(item, tuple) and item[0] is Ellipsis and item[1] == 3:
            for row in self.rows:
                row[3] = float(value)


class _FakeCol:
    def __init__(self, rows, col_idx):
        self.rows = rows
        self.col_idx = col_idx

    def __eq__(self, other):
        return [r[self.col_idx] == other for r in self.rows]

    def __gt__(self, other):
        return [r[self.col_idx] > other for r in self.rows]

    def __setitem__(self, mask, value):
        for row, flag in zip(self.rows, mask):
            if flag:
                row[self.col_idx] = float(value)


def _load_module(rel_path, mod_name, extra_stubs=None):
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
    else:
        np_mod = types.ModuleType("numpy")
        np_mod.float32 = "float32"
        np_mod.ndarray = _FakeOccArray
        np_mod.array = lambda data, dtype=None: _FakeOccArray(data)
        np_mod.zeros = lambda n: [0.0] * n
        np_mod.load = lambda path: _FakeOccArray([[1, 2, 3, 0], [4, 5, 6, 7]])
        _set_mod("numpy", np_mod)

    class _Registry:
        def register_module(self):
            def _wrap(cls):
                return cls

            return _wrap

    mmcv_mod = types.ModuleType("mmcv")
    mmcv_mod.track_iter_progress = lambda items: items
    mmcv_mod.check_file_exist = lambda path: None
    mmcv_mod.dump = lambda data, path: None
    mmcv_mod.is_filepath = lambda path: True
    _set_mod("mmcv", mmcv_mod)

    mmdet_mod = types.ModuleType("mmdet")
    mmdet_datasets = types.ModuleType("mmdet.datasets")
    mmdet_builder = types.ModuleType("mmdet.datasets.builder")
    mmdet_builder.PIPELINES = _Registry()
    mmdet_pipelines = types.ModuleType("mmdet.datasets.pipelines")
    mmdet_pipelines.LoadAnnotations = object
    mmdet_pipelines.LoadImageFromFile = object
    _set_mod("mmdet", mmdet_mod)
    _set_mod("mmdet.datasets", mmdet_datasets)
    _set_mod("mmdet.datasets.builder", mmdet_builder)
    _set_mod("mmdet.datasets.pipelines", mmdet_pipelines)

    mmdet3d_mod = types.ModuleType("mmdet3d")
    mmdet3d_core = types.ModuleType("mmdet3d.core")
    mmdet3d_points = types.ModuleType("mmdet3d.core.points")
    mmdet3d_points.BasePoints = object
    mmdet3d_points.get_points_type = lambda *args, **kwargs: None
    mmdet3d_bbox = types.ModuleType("mmdet3d.core.bbox")
    mmdet3d_box_ops = types.ModuleType("mmdet3d.core.bbox.box_np_ops")
    mmdet3d_box_ops.points_cam2img = lambda *args, **kwargs: None
    mmdet3d_datasets = types.ModuleType("mmdet3d.datasets")
    mmdet3d_datasets.NuScenesDataset = type("NuScenesDataset", (), {"NameMapping": {}})
    _set_mod("mmdet3d", mmdet3d_mod)
    _set_mod("mmdet3d.core", mmdet3d_core)
    _set_mod("mmdet3d.core.points", mmdet3d_points)
    _set_mod("mmdet3d.core.bbox", mmdet3d_bbox)
    _set_mod("mmdet3d.core.bbox.box_np_ops", mmdet3d_box_ops)
    _set_mod("mmdet3d.datasets", mmdet3d_datasets)

    if extra_stubs:
        for name, mod in extra_stubs.items():
            _set_mod(name, mod)

    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    loaded = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(loaded)
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
    return loaded, np_mod, has_real_np


class TestOccPathLoading(unittest.TestCase):
    def test_load_occupancy_falls_back_to_npy_extension(self):
        loading_mod, np_mod, has_real_np = _load_module(
            "projects/mmdet3d_plugin/datasets/pipelines/loading.py",
            "surroundocc_loading",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "sample.pcd.bin"
            npy_path = Path(str(base_path) + ".npy")
            if has_real_np:
                data = np_mod.array([[1, 2, 3, 0], [4, 5, 6, 7]], dtype=np_mod.float32)
                np_mod.save(npy_path, data)
            else:
                npy_path.write_bytes(b"placeholder")
                orig_load = loading_mod.np.load

                def _checked_load(path):
                    if not Path(path).exists():
                        raise FileNotFoundError(path)
                    return orig_load(path)

                loading_mod.np.load = _checked_load

            loader = loading_mod.LoadOccupancy(use_semantic=True)
            results = loader({"occ_path": str(base_path)})
            self.assertIn("gt_occ", results)
            self.assertEqual(results["gt_occ"].shape, (2, 4))

    def test_nuscenes_converter_appends_npy_to_occ_path(self):
        class _Quaternion:
            def __init__(self, rot):
                self.rotation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

        nusc_mod = types.ModuleType("nuscenes")
        nusc_nuscenes = types.ModuleType("nuscenes.nuscenes")
        nusc_nuscenes.NuScenes = object
        nusc_utils = types.ModuleType("nuscenes.utils")
        nusc_geom = types.ModuleType("nuscenes.utils.geometry_utils")
        nusc_geom.view_points = lambda *args, **kwargs: None
        pyquat = types.ModuleType("pyquaternion")
        pyquat.Quaternion = _Quaternion
        shapely_mod = types.ModuleType("shapely")
        shapely_geom = types.ModuleType("shapely.geometry")
        shapely_geom.MultiPoint = object
        shapely_geom.box = lambda *args, **kwargs: None

        converter_mod, _, _ = _load_module(
            "tools/data_converter/nuscenes_converter.py",
            "surroundocc_nuscenes_converter",
            extra_stubs={
                "nuscenes": nusc_mod,
                "nuscenes.nuscenes": nusc_nuscenes,
                "nuscenes.utils": nusc_utils,
                "nuscenes.utils.geometry_utils": nusc_geom,
                "pyquaternion": pyquat,
                "shapely": shapely_mod,
                "shapely.geometry": shapely_geom,
            },
        )
        converter_mod.obtain_sensor2top = (
            lambda *args, **kwargs: {"data_path": "cam.jpg"}
        )

        class _FakeNusc:
            def __init__(self):
                self.sample = [
                    {
                        "token": "s1",
                        "prev": "",
                        "next": "",
                        "scene_token": "sc1",
                        "timestamp": 100,
                        "data": {
                            "LIDAR_TOP": "lt1",
                            "CAM_FRONT": "c1",
                            "CAM_FRONT_RIGHT": "c2",
                            "CAM_FRONT_LEFT": "c3",
                            "CAM_BACK": "c4",
                            "CAM_BACK_LEFT": "c5",
                            "CAM_BACK_RIGHT": "c6",
                        },
                    }
                ]

            def get(self, table, token):
                if table == "sample_data":
                    return {
                        "calibrated_sensor_token": "cs1",
                        "ego_pose_token": "ep1",
                        "prev": "",
                    }
                if table == "calibrated_sensor":
                    return {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
                if table == "ego_pose":
                    return {"translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
                if table == "scene":
                    return {"name": "scene-0001"}
                return {}

            def get_sample_data(self, token):
                if token == "lt1":
                    return (
                        "./data/nuscenes/samples/LIDAR_TOP/sample001.pcd.bin",
                        [],
                        None,
                    )
                return ("./data/nuscenes/samples/CAM_FRONT/cam.jpg", [], None)

        class _FakeCanBus:
            def get_messages(self, scene_name, msg_type):
                raise RuntimeError("no can bus")

        train_infos, _ = converter_mod._fill_trainval_infos(
            _FakeNusc(),
            _FakeCanBus(),
            train_scenes={"sc1"},
            val_scenes=set(),
            test=True,
        )
        self.assertEqual(len(train_infos), 1)
        self.assertEqual(
            train_infos[0]["occ_path"],
            "./data/nuscenes_occ/samples/sample001.pcd.bin.npy",
        )


if __name__ == "__main__":
    unittest.main()
