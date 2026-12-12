"""Run budgeted sequential testing with cumulative selected feedback."""
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ..quality import QUALITY_METRICS, QUALITY_BINARY
from ..matrices.io import MIXED13_METRICS

from .core.io import file_hash as sha, jsonable
from .core.response_predictors import (
    CASE_ORDER_SEED, TABPFN_FEATURE_LIMIT, GeneralizedSVD,
    predict_generalized_tabpfn,
)
from ..matrices.io import BEHAVIOR4_METRICS, DIAGNOSTIC_METRICS, MIXED10_METRICS, PERFORMANCE_METRICS

METRICS = list(PERFORMANCE_METRICS)
INITIAL = [444, 157, 62, 349, 369, 455, 334, 408, 215, 342, 450, 359, 443,
           156, 164, 176, 147, 174, 232, 166]
SCENE_IDS = tuple(f"east500-{i:04d}" for i in range(1, 501))
CHECKPOINTS = {
    "classifier": "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
    "regressor": "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736",
}
PREDICTOR_VERSION = "revision1"
FRONT_ACTION = "front_vehicle_passage_action"
FEEDBACK_GROUPS = {
    "performance": PERFORMANCE_METRICS,
    "quality": QUALITY_METRICS,
    "mixed13": MIXED13_METRICS,
    "behavior4": BEHAVIOR4_METRICS,
    "mixed10": MIXED10_METRICS,
}


@dataclass(frozen=True)
class Protocol:
    batch_size: int
    adaptive_batches: int
    random_seed: int
    use_all_performance_feedback: bool = False
    budget_limit: int | None = None

    @property
    def budget(self):
        return self.budget_limit if self.budget_limit is not None else len(INITIAL) + self.batch_size * self.adaptive_batches


PROTOCOLS = {
    "budget80": Protocol(batch_size=5, adaptive_batches=12, random_seed=20261030,
                         use_all_performance_feedback=True),
    "budget100": Protocol(batch_size=8, adaptive_batches=10, random_seed=20261020),
}


def resolve_protocol(protocol, run_plan=None):
    if protocol != "custom":
        if protocol not in PROTOCOLS:
            raise ValueError("未知测试配置。")
        return PROTOCOLS[protocol]
    plan = run_plan or {}
    budget, batch = plan.get("budget"), plan.get("batch_size")
    if type(budget) is not int or type(batch) is not int or not 21 <= budget <= 1000 or not 1 <= batch <= 980:
        raise ValueError("自定义总预算应为 21–1000 场，每批为 1–980 场；首批固定 20 场。")
    return Protocol(batch, (budget - 20 + batch - 1) // batch, 20261020, True, budget)


def selection_plan(cube, candidate_scene_ids=None, scene_ids=None):
    scenes = tuple(SCENE_IDS if scene_ids is None else scene_ids)
    if (any(not isinstance(s, str) or not s.strip() for s in scenes) or len(set(scenes)) != len(scenes)
            or np.asarray(cube).ndim != 3 or np.asarray(cube).shape[1] != len(scenes)):
        raise ValueError("矩阵场景标识必须唯一，并与场景列逐一对应。")
    candidates = list(scenes) if candidate_scene_ids is None else candidate_scene_ids
    missing = [s for s in candidates if s not in scenes] if isinstance(candidates, list) else []
    if missing:
        raise ValueError(f"所选场景中有 {len(missing)} 场缺少当前病例矩阵记录，请先补齐病例测量：" + ", ".join(str(s) for s in missing[:5]))
    if (not isinstance(candidates, list) or len(candidates) < 20 or
            any(not isinstance(s, str) or s not in scenes for s in candidates) or
            len(set(candidates)) != len(candidates)):
        raise ValueError("候选池至少需要 20 个唯一且在参考矩阵中的场景。")
    index = {scene: i for i, scene in enumerate(scenes)}
    indices = sorted(index[s] for s in candidates)
    if np.asarray(cube).shape[2] not in (9, 13) and scenes == SCENE_IDS and set(INITIAL).issubset(indices):
        initial, rule = INITIAL.copy(), "frozen_initial"
    else:
        # Greedy log-det gain for I + Z_selected.T @ Z_selected.
        # Build features exclusively from historical cases, with missingness masks.
        raw = np.asarray(cube)[:, indices, :].transpose(1, 0, 2).reshape(len(indices), -1)
        valid = np.isfinite(raw)
        count = valid.sum(axis=0)
        mean = np.divide(np.where(valid, raw, 0).sum(axis=0), count, out=np.zeros(raw.shape[1]), where=count > 0)
        centered = np.where(valid, raw - mean, 0)
        scale = np.sqrt(np.divide((centered ** 2).sum(axis=0), count, out=np.ones(raw.shape[1]), where=count > 0))
        z = np.concatenate((centered / np.maximum(scale, 1e-8), valid.astype(float)), axis=1)
        z /= np.sqrt(z.shape[1])
        gram = z @ z.T
        selected = []
        for _ in range(20):
            gain = np.diag(gram).copy()
            gain[selected] = -np.inf
            pivot = int(np.argmax(gain))
            selected.append(pivot)
            column = gram[:, pivot].copy()
            gram -= np.outer(column, column) / (1 + max(float(gram[pivot, pivot]), 0))
        initial, rule = [indices[i] for i in selected], "candidate_doptimal"
    return dict(indices=initial, scene_ids=[scenes[i] for i in initial], selection_rule=rule,
                candidate_indices=indices, source="historical response D-optimal")


def metric_types(metrics):
    return tuple("binary" if key in METRICS[1:] or key in QUALITY_BINARY else "continuous" for key in metrics)


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def validated_cube(path, digest, case_ids):
    """Read the historical six-outcome East500 response matrix."""
    from ..matrices import load_matrix

    if sha(path) != digest:
        raise ValueError("Response matrix changed")
    cube, stored_cases, scenes, metrics = load_matrix(path)
    if list(stored_cases) != list(case_ids) or tuple(scenes) != SCENE_IDS or metrics != METRICS:
        raise ValueError("Response matrix case, scene or metric order differs")
    cube.setflags(write=False)
    return cube


def _case_subset(cube, case_ids, selected_case_ids):
    ids = list(case_ids) if case_ids is not None else [f"case-{i:06d}" for i in range(len(cube))]
    if (len(ids) != len(cube) or any(not isinstance(key, str) or not key.strip() for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("case_ids must contain one unique nonempty ID per case")
    if selected_case_ids is None:
        return cube, ids
    selected = list(selected_case_ids)
    if not selected or any(key not in ids for key in selected) or len(set(selected)) != len(selected):
        raise ValueError("Select distinct case IDs present in the response matrix")
    index = {key: i for i, key in enumerate(ids)}
    return cube[[index[key] for key in selected]], selected


class Predictor:
    """Shared SVD or TabPFN response predictor for sequential testing."""

    def __init__(self, cube, method, side=None, checkpoints=None, device="cpu", *,
                 metrics=PERFORMANCE_METRICS, case_ids=None):
        if method not in ("svd", "tabpfn"):
            raise ValueError("Choose svd or tabpfn")
        if side is not None:
            raise ValueError("Pass historical metrics in the typed response matrix")
        self.method = method
        self.metrics = tuple(metrics)
        self.types = metric_types(metrics)
        self.cube, self.case_ids = _case_subset(np.array(cube, dtype=float, copy=True), case_ids, None)
        self.cube.setflags(write=False)
        self.checkpoints = dict(checkpoints or {})
        self.device = device
        self.svd = None
        if method == "svd":
            self.svd = GeneralizedSVD(self.cube, self.types, rank=4, ridge=4.)
        else:
            required = {"classifier" if kind == "binary" else "regressor" for kind in self.types}
            for key in sorted(required):
                path = self.checkpoints.get(key)
                if path is None or not Path(path).is_file() or sha(path) != CHECKPOINTS[key]:
                    raise ValueError(f"Supply the pinned local TabPFN {key} checkpoint")

    def fit(self, seen, observed):
        if self.svd is not None:
            prediction = self.svd.fit(seen, observed)
            info = []
            for name, column in zip(self.metrics, np.asarray(observed).T):
                values = column[np.isfinite(column)]
                uses_basis = len(np.unique(values)) >= 2
                info.append({"metric": name, "estimator": "revision1_svd",
                             "valid_probe_count": len(values), "uses_metric_basis": uses_basis})
            return prediction, info
        prediction, info = predict_generalized_tabpfn(
            self.cube, seen, observed, self.types, case_ids=self.case_ids,
            classifier_checkpoint=self.checkpoints.get("classifier"),
            regressor_checkpoint=self.checkpoints.get("regressor"),
            device=self.device,
        )
        return prediction, [dict(row, metric=name) for row, name in zip(info, self.metrics)]


def _validate_values(values, types):
    finite = np.isfinite(values)
    if np.isinf(values).any() or ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("Scores must be in [0,1] or unavailable")
    for j, kind in enumerate(types):
        if kind == "binary":
            column = values[..., j]
            if not np.isin(column[np.isfinite(column)], [0, 1]).all():
                raise ValueError("Binary scores must be 0, 1 or unavailable")


def _ranking_direction(objective, direction):
    default = "low" if objective in (*QUALITY_METRICS, METRICS[0], *METRICS[3:]) else "high"
    if direction is not None and (direction not in ("low", "high")
                                  or (objective != FRONT_ACTION and direction != default)):
        raise ValueError("Choose the metric's risk direction; front vehicle passage permits high or low")
    return direction or default


def run_arm(cube, *, method, oracle, output, metadata=None, protocol="budget80", case_ids=None,
            selected_case_ids=None, scene_ids=None, metrics=PERFORMANCE_METRICS, objective=None,
            direction=None, checkpoints=None, device="cpu", side=None, feedback_group=None,
            prediction_guard=None, run_plan=None, candidate_scene_ids=None,
            shared_selection=None, follows_shared_selection=False, prediction_cache=None):
    """Run one objective. The oracle receives only the newly selected indices.

    The oracle returns metric rows in the supplied order. Use null/NaN for
    unavailable values. The feedback group limits the target labels used to fit
    the predictor. Each round records the ranking, selected IDs and measured rows.
    """
    if (protocol not in PROTOCOLS and protocol != "custom") or method not in ("svd", "tabpfn", "random"):
        raise ValueError("Choose configuration budget80/budget100 and method svd/tabpfn/random")
    if side is not None:
        raise ValueError("Pass historical metrics in the typed response matrix")
    config = resolve_protocol(protocol, run_plan)
    metrics = tuple(metrics)
    if metrics not in (PERFORMANCE_METRICS, DIAGNOSTIC_METRICS, BEHAVIOR4_METRICS, MIXED10_METRICS, QUALITY_METRICS, MIXED13_METRICS):
        raise ValueError("Use a declared performance, behavior or mixed metric order")
    scene_ids = tuple(scene_ids) if scene_ids is not None else SCENE_IDS
    cube = np.asarray(cube, dtype=float)
    if (cube.ndim != 3 or cube.shape[1:] != (len(scene_ids), len(metrics))
            or cube.shape[0] < (2 if method == "svd" else 1)):
        raise ValueError("Matrix shape must match case IDs, scene IDs and the declared metrics")
    cube, ids = _case_subset(cube, case_ids, selected_case_ids)
    types = metric_types(metrics)
    _validate_values(cube, types)
    if method == "svd" and len(ids) < 2:
        raise ValueError("SVD requires at least two selected cases")
    if objective is None:
        objective = "collision_event" if "collision_event" in metrics else metrics[0]
    if objective not in metrics:
        raise ValueError("Select an objective from the chosen metric group")
    objective_index = metrics.index(objective)
    direction = _ranking_direction(objective, direction)
    if feedback_group is None:
        feedback_group = "quality" if metrics == QUALITY_METRICS else "mixed13" if metrics == MIXED13_METRICS else ("performance" if config.use_all_performance_feedback and metrics == PERFORMANCE_METRICS
                          else "objective")
    if feedback_group == "objective":
        feedback_metrics = (objective,)
    else:
        if feedback_group not in FEEDBACK_GROUPS:
            raise ValueError("Choose feedback group objective, performance, behavior4 or mixed10")
        feedback_metrics = FEEDBACK_GROUPS[feedback_group]
        if any(metric not in metrics for metric in feedback_metrics):
            raise ValueError("The response matrix must include every metric in the feedback group")
        if objective not in feedback_metrics:
            raise ValueError("The feedback group must include the ranking objective")
    excluded_feedback = [index for index, metric in enumerate(metrics) if metric not in feedback_metrics]
    feedback_scope = ("objective_only" if feedback_group == "objective" else
                      "all_metrics" if feedback_metrics == metrics else "metric_subset")
    selection = selection_plan(cube, candidate_scene_ids, scene_ids)
    initial = selection["indices"]
    candidates = selection["candidate_indices"]
    if config.budget > len(candidates):
        raise ValueError("总测试预算超过所选候选场景数。")
    predictor = (None if method == "random" else
                 Predictor(cube, method, checkpoints=checkpoints, device=device,
                           metrics=metrics, case_ids=ids))
    remaining_random = np.random.Generator(np.random.PCG64(config.random_seed)).permutation(
        sorted(set(candidates) - set(initial))).tolist()
    feature_count = 2 * len(ids) * len(metrics)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    details = {
        **(metadata or {}), "schema": "head.recommendation.run.v2", "protocol": protocol,
        "method": method, "predictor_version": None if method == "random" else PREDICTOR_VERSION,
        "metrics": metrics, "objective": objective, "direction": direction, "case_ids": ids,
        "case_count": len(ids), "scene_ids": scene_ids, "initial_indices": initial,
        "initial_scene_ids": [scene_ids[i] for i in initial], "initial_size": len(initial),
        "initial_selection": selection["selection_rule"], "candidate_indices": candidates, "budget": config.budget,
        "batch_size": config.batch_size, "rounds": config.adaptive_batches + 1,
        "adaptive_batches": config.adaptive_batches, "feedback_scope": feedback_scope,
        "feedback_group": feedback_group, "feedback_metrics": feedback_metrics,
        "random_seed": config.random_seed if method == "random" else None,
        "rank": 4 if method == "svd" else None, "ridge": 4. if method == "svd" else None,
        "tabpfn_feature_count": feature_count if method == "tabpfn" else None,
        "tabpfn_ignore_pretraining_limits": feature_count > TABPFN_FEATURE_LIMIT
        if method == "tabpfn" else None,
        "tabpfn_case_order_seed": CASE_ORDER_SEED if method == "tabpfn" else None,
        "tabpfn_seed": 20261020 if method == "tabpfn" else None,
        "tabpfn_checkpoint_sha256": {
            key: CHECKPOINTS[key] for key in CHECKPOINTS
            if ("binary" if key == "classifier" else "continuous") in types
        } if method == "tabpfn" else {},
        "acquisition": "fixed remaining-scene permutation" if method == "random"
        else "objective priority descending; ascending scene index breaks ties",
        "source_sha256": sha(__file__),
        "predictor_source_sha256": sha(Path(__file__).with_name("core") / "response_predictors.py")
        if method != "random" else None,
    }
    save(out / "protocol.json", details)
    seen, records = [], []
    observed = np.empty((0, len(metrics)))
    with (out / "selection_intents.jsonl").open("x", encoding="utf-8") as journal:
        for round_index in range(config.adaptive_batches + 1):
            prediction, diagnostics, scores, cutoff, eligible = None, [], None, None, None
            context = observed.copy()
            context[:, excluded_feedback] = np.nan
            context_sha = hashlib.sha256(json.dumps(
                [seen, jsonable(context)], separators=(",", ":"), allow_nan=False
            ).encode()).hexdigest()
            prediction_reused = None
            batch_size = min(config.batch_size, config.budget - len(seen))
            if not seen:
                chosen = initial.copy()
                selection_rule = selection["selection_rule"]
            elif method == "random":
                offset = len(seen) - len(initial)
                chosen = remaining_random[offset:offset + batch_size]
                eligible = len(candidates) - len(seen)
                selection_rule = "fixed_random"
            else:
                selection_rule = "predicted_objective_priority"
                def fit():
                    with prediction_guard() if prediction_guard is not None else nullcontext():
                        return predictor.fit(np.asarray(seen, dtype=int), context)

                if prediction_cache is None:
                    prediction, diagnostics = fit()
                else:
                    (prediction, diagnostics), prediction_reused = prediction_cache(context_sha, fit)
                if (prediction.shape != (len(scene_ids), len(metrics))
                        or not np.isfinite(prediction).all()
                        or ((prediction < 0) | (prediction > 1)).any()):
                    raise ValueError("Invalid prediction matrix")
                values = prediction[:, objective_index]
                scores = values if direction == "high" else 1 - values
                remaining = sorted(set(candidates) - set(seen),
                                   key=lambda i: (-float(scores[i]), i))
                eligible = len(remaining)
                chosen = remaining[:batch_size]
                if len(remaining) > batch_size:
                    next_index = remaining[batch_size]
                    last_selected = float(scores[chosen[-1]])
                    first_unselected = float(scores[next_index])
                    cutoff = {"last_selected_priority": last_selected,
                              "first_unselected_scene_id": scene_ids[next_index],
                              "first_unselected_priority": first_unselected,
                              "tie_at_cutoff": last_selected == first_unselected}
            if shared_selection is not None and scores is not None:
                chosen = shared_selection(round_index, chosen, context_sha)
                if (len(chosen) != batch_size or len(set(chosen)) != batch_size
                        or not set(chosen).issubset(remaining)):
                    raise ValueError("Shared selection does not match the untested candidate pool")
                if follows_shared_selection:
                    selection_rule = "shared_primary_selection"
                    cutoff = None
            selected_rankings = [
                {"rank": rank, "scene_id": scene_ids[i], "index": i,
                 "predicted_value": None if prediction is None else float(prediction[i, objective_index]),
                 "priority": None if scores is None else float(scores[i])}
                for rank, i in enumerate(chosen, start=1)
            ]
            intent = {
                "round": round_index, "budget": len(seen) + len(chosen), "indices": chosen,
                "scene_ids": [scene_ids[i] for i in chosen], "objective": objective,
                "direction": direction, "candidate_count": eligible, "cutoff": cutoff,
                "selection_rule": selection_rule, "selected_rankings": selected_rankings,
                "prior_context_sha256": context_sha,
                "prediction_matrix": None if prediction is None else prediction.tolist(),
                "prediction": None if prediction is None else prediction[:, objective_index].tolist(),
                "diagnostics": diagnostics,
            }
            if prediction_reused is not None:
                intent["prediction_reused"] = prediction_reused
            journal.write(json.dumps(intent, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            feedback = np.asarray(oracle(chosen.copy()), dtype=float)
            if feedback.shape != (len(chosen), len(metrics)):
                raise ValueError("Oracle must return one row per selected scene")
            _validate_values(feedback, types)
            row = dict(intent, feedback=jsonable(feedback),
                       objective_evaluable_count=int(np.isfinite(feedback[:, objective_index]).sum()))
            save(out / f"round-{round_index:02d}.json", row)
            records.append(row)
            seen.extend(chosen)
            observed = np.concatenate([observed, feedback])
    if len(seen) != config.budget or len(set(seen)) != config.budget:
        raise ValueError("Selection budget mismatch")
    save(out / "trajectory.json", records)
    save(out / "run_complete.json", {
        "passed": True, "budget": config.budget, "rounds": len(records),
        "trajectory_sha256": sha(out / "trajectory.json"),
    })
    return records
