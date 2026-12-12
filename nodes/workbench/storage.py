"""Atomic platform metadata and immutable imported matrices."""
from contextlib import contextmanager
from pathlib import Path
import base64
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

import numpy as np

from ..matrices.io import load_matrix
from ..quality import QUALITY_METRICS, QUALITY_PROTOCOL
from ..recommendation.sequential_testing import SCENE_IDS


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    @staticmethod
    def identity(value, length=32):
        if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{%d}" % length, value):
            raise ValueError("资源编号无效。")
        return value

    def path(self, key):
        key = self.identity(key)
        legacy = self.root / "experiments" / key
        if legacy.exists():
            return legacy
        return next((self.root / "experiment-groups").glob(f"*/jobs/{key}"), legacy)

    def group_path(self, key):
        return self.root / "experiment-groups" / self.identity(key)

    def is_read_only(self, key):
        return bool(self.job(key).get("read_only"))

    def assert_writable(self, key):
        job = key if isinstance(key, dict) else self.job(key)
        if job.get("read_only"):
            raise ValueError("历史示例仅供查看；请新建实验进行测试。")

    def feedback_path(self, job, identity):
        if job.get("group") and (identity == "initial" or identity.startswith("random-")):
            return self.group_path(job["group"]["id"]) / (identity + ".json")
        if job.get("config", {}).get("selection_mode") == "shared" and identity != "initial":
            identity = "shared-" + identity.split("-", 1)[1]
        return self.path(job["id"]) / "feedback" / (identity + ".json")

    def job(self, key):
        with self.lock:
            path = self.path(key) / "experiment.json"
            if not path.is_file():
                raise ValueError("诊断任务不存在。")
            return json.loads(path.read_text())

    def save(self, job):
        self.assert_writable(job)
        with self.lock:
            job["updated_at"] = time.time()
            atomic_json(self.path(job["id"]) / "experiment.json", job)

    def save_group(self, group, jobs):
        """Publish all member jobs in one rename before launching their workers."""
        destination = self.group_path(group["id"])
        with self.lock:
            destination.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".experiment-group-", dir=self.root))
            try:
                for job in jobs:
                    job["updated_at"] = time.time()
                    atomic_json(stage / "jobs" / self.identity(job["id"]) / "experiment.json", job)
                stage.rename(destination)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)

    def jobs(self):
        with self.lock:
            paths = [*(self.root / "experiments").glob("*/experiment.json"),
                     *(self.root / "experiment-groups").glob("*/jobs/*/experiment.json")]
            values = [json.loads(path.read_text()) for path in paths]
        return sorted(values, key=lambda value: value["created_at"], reverse=True)

    @staticmethod
    def experiment_key(job):
        return (job.get("group") or job)["id"]

    def experiment_displays(self, jobs=None):
        """Assign one permanent display number per experiment or group."""
        path = self.root / "experiment-display.json"
        with self.lock:
            registry = json.loads(path.read_text()) if path.is_file() else {}
            numbers = registry.setdefault("numbers", {})
            if jobs is None:
                jobs = self.jobs()
            tasks = {}
            for job in sorted(jobs, key=lambda item: (item["created_at"], item["id"])):
                tasks.setdefault(self.experiment_key(job), job)
            changed = False
            if not numbers:
                for key, job in tasks.items():
                    name = (job.get("group") or job)["name"]
                    if re.fullmatch(r"E[0-9]{3,}", name) and int(name[1:]) > 0:
                        number = int(name[1:])
                        if number not in numbers.values():
                            numbers[key] = number
                            changed = True
            next_number = max(numbers.values(), default=0) + 1
            for key in tasks:
                if key not in numbers:
                    numbers[key] = next_number
                    next_number += 1
                    changed = True
            if changed:
                atomic_json(path, registry)
            return {key: self._experiment_display(job, key, registry)
                    for key, job in tasks.items()}

    def _experiment_display(self, job, key, registry):
        number = registry["numbers"][key]
        return dict(code=f"E{number:03d}",
                    read_only=bool(job.get("read_only")), origin=job.get("origin"),
                    target_model=job.get("target_model") or registry.get("models", {}).get(key),
                    archived_reason=registry.get("archived", {}).get(key),
                    hit_thresholds=registry.get("hit_thresholds", {}).get(key, {}),
                    truth_available=(self.root / "truth" / (key + ".json")).is_file(),
                    autoevo=bool(re.search(r" · AutoEvo [a-f0-9]{32}$", job["name"])),
                    initial_selection=job.get("initial_selection"),
                    tabpfn_devices=(job.get("settings", {}).get("devices") or [])
                    if "tabpfn" in job["config"]["methods"] else [])

    def experiment_display(self, job):
        key = self.experiment_key(job)
        path = self.root / "experiment-display.json"
        with self.lock:
            if path.is_file():
                registry = json.loads(path.read_text())
                if key in registry["numbers"]:
                    return self._experiment_display(job, key, registry)
            return self.experiment_displays()[key]

    def experiment_truth(self, member):
        job = self.job(member)
        key = self.identity(self.experiment_key(job))
        path = self.root / "truth" / (key + ".json")
        return json.loads(path.read_text()) if path.is_file() else None

    def settings(self):
        path = self.root / "settings.json"
        with self.lock:
            return json.loads(path.read_text()) if path.is_file() else dict(device="cpu", checkpoints={})

    def save_settings(self, value):
        device = value.get("device", "cpu")
        if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("计算设备无效。")
        devices = value.get('devices')
        if devices is not None and (not isinstance(devices, list) or not 1 <= len(devices) <= 8
                or any(not isinstance(d, str) or not re.fullmatch(r"cuda:[0-9]+", d) for d in devices)
                or len(set(devices)) != len(devices)):
            raise ValueError('并行设备应为不重复的 CUDA 设备列表。')
        if devices:
            device = devices[0]
        checkpoints = {}
        for kind in ("classifier", "regressor"):
            path = value.get("checkpoints", {}).get(kind, "")
            if not isinstance(path, str) or len(path) > 4096:
                raise ValueError("检查点路径无效。")
            if path:
                checkpoints[kind] = str(Path(path).expanduser().resolve())
        result = dict(device=device, checkpoints=checkpoints)
        if devices:
            result["devices"] = list(devices)
        with self.lock:
            atomic_json(self.root / "settings.json", result)
        return result

    def matrix_path(self, key):
        return self.root / "matrices" / (self.identity(key, 64) + ".npz")

    def matrices(self):
        with self.lock:
            rows = [json.loads(path.read_text()) for path in (self.root / "matrices").glob("*.json")]
            superseded = {m.get("replaces_matrix_id") for m in rows}
            return sorted([m for m in rows if m["id"] not in superseded],
                    key=lambda m: (m.get("score_protocol") != QUALITY_PROTOCOL, m["name"]))

    def matrix(self, key):
        path = self.matrix_path(key).with_suffix(".json")
        if not path.is_file():
            raise ValueError("请先导入历史病例响应矩阵。")
        return json.loads(path.read_text())

    def import_matrix(self, filename, encoded):
        if not isinstance(filename, str) or not filename.lower().endswith(".npz"):
            raise ValueError("请选择无 pickle 的 NPZ 响应矩阵。")
        if not isinstance(encoded, str):
            raise ValueError("矩阵文件内容无效。")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as error:
            raise ValueError("矩阵编码无效。") from error
        if not 0 < len(raw) <= 64 * 1024 * 1024:
            raise ValueError("矩阵文件须在 64 MB 以内。")
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(p.file_size for p in archive.infolist()) > 256 * 1024 * 1024:
                    raise ValueError("矩阵展开后超过 256 MB。")
        except zipfile.BadZipFile as error:
            raise ValueError("不是有效的 NPZ 文件。") from error
        key = hashlib.sha256(raw).hexdigest()
        path = self.matrix_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if not path.exists():
                path.write_bytes(raw)
            try:
                cube, cases, scenes, metrics = load_matrix(path)
            except Exception:
                if not path.with_suffix(".json").exists():
                    path.unlink(missing_ok=True)
                raise
            result = dict(id=key, name=Path(filename).name, imported_at=time.time(),
                          case_count=len(cases), scene_count=len(scenes), metrics=list(metrics),
                          case_ids=list(cases), scene_ids=list(scenes),
                          valid_count=int(np.isfinite(cube).sum()), value_count=int(cube.size),
                          canonical_east500=tuple(scenes) == SCENE_IDS,
                          provenance_status="external_unverified", size=len(raw))
            if tuple(metrics[:9]) == QUALITY_METRICS:
                result.update(score_protocol=QUALITY_PROTOCOL, evaluation_scope="model_controlled")
            atomic_json(path.with_suffix(".json"), result)
        return result

    @contextmanager
    def edit(self, key):
        with self.lock:
            job = self.job(key)
            self.assert_writable(job)
            yield job
            self.save(job)
