"""Estimate joint response from real arm logs and replay held-out commands."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import lfilter

from .common import WEB_DATA, json_file
from .episodes import ALOHA_INDICES, ALOHA_JOINTS, ALOHA_ORIGIN, ALOHA_REVISION

DT = .02
FIT = tuple(range(35))
VALIDATE = tuple(range(35, 40))
TEST = tuple(range(40, 50))


@dataclass(frozen=True)
class Response:
    alpha: float
    bias_rad_per_sample: float
    delay_samples: int


def delayed(commands, lag):
    index = np.maximum(np.arange(len(commands)) - lag, 0)
    return commands[index]


def rollout(commands, q0, model):
    """Roll ahead without using subsequent encoder positions."""
    delayed_input = delayed(commands[:-1], model.delay_samples)
    inputs = model.alpha * delayed_input + model.bias_rad_per_sample
    inertia = 1 - model.alpha
    tail, _ = lfilter([1.0], [1.0, -inertia], inputs, zi=[inertia * q0])
    return np.r_[q0, tail]


def fit_at_delay(runs, lag):
    deviations = np.concatenate([delayed(command[:-1], lag) - q[:-1] for q, command in runs])
    differences = np.concatenate([np.diff(q) for q, _ in runs])
    centered = deviations - deviations.mean()
    gain = np.dot(centered, differences) / max(np.dot(centered, centered), 1e-12)
    alpha = float(np.clip(gain, .005, .995))
    bias = float(np.mean(differences - alpha * deviations))
    return Response(alpha, bias, lag)


def choose_response(train, validation):
    candidates = [fit_at_delay(train, lag) for lag in range(11)]
    return min(candidates, key=lambda model: float(np.mean([
        np.mean((rollout(command, q[0], model)[1:] - q[1:]) ** 2)
        for q, command in validation
    ])))


def rmse_deg(errors):
    return float(np.rad2deg(np.sqrt(np.mean(np.square(errors)))))


def build_identification(source):
    arrays = {}
    for index, frames in source.groupby("episode_index", sort=True):
        q = np.stack(frames["observation.state"]).astype(float)[:, ALOHA_INDICES]
        u = np.stack(frames["action"]).astype(float)[:, ALOHA_INDICES]
        arrays[int(index)] = (q, u)

    models, scores, traces = [], [], {}
    for axis, name in enumerate(ALOHA_JOINTS):
        response = choose_response([(arrays[i][0][:, axis], arrays[i][1][:, axis]) for i in FIT],
                                   [(arrays[i][0][:, axis], arrays[i][1][:, axis]) for i in VALIDATE])
        models.append({"joint": name, **asdict(response),
                       "effective_tau_ms": round(-DT / np.log1p(-response.alpha) * 1000, 2)})
        scores.append({"joint": name, "sq_instantaneous": [], "sq_model": []})

    for index in TEST:
        q, u = arrays[index]
        traces[str(index)] = []
        for axis, model in enumerate(models):
            measured, commanded = q[:, axis], u[:, axis]
            response = Response(model["alpha"], model["bias_rad_per_sample"], model["delay_samples"])
            estimate = rollout(commanded, measured[0], response)
            baseline_error = commanded[1:] - measured[1:]
            response_error = estimate[1:] - measured[1:]
            scores[axis]["sq_instantaneous"].append(np.mean(baseline_error ** 2))
            scores[axis]["sq_model"].append(np.mean(response_error ** 2))
            indices = np.unique(np.r_[np.arange(0, len(measured), 4), len(measured) - 1])
            series = np.rad2deg(np.column_stack((measured, commanded, estimate))[indices])
            traces[str(index)].append({
                "points": np.round(np.c_[indices * DT, series], 4).tolist(),
                "baseline_rmse_deg": round(rmse_deg(baseline_error), 3),
                "model_rmse_deg": round(rmse_deg(response_error), 3),
            })

    baseline = np.array([score["sq_instantaneous"] for score in scores])
    corrected = np.array([score["sq_model"] for score in scores])
    bootstrap = np.random.default_rng(606).integers(0, len(TEST), (2000, len(TEST)))
    baseline_rmse = float(np.rad2deg(np.sqrt(baseline.mean())))
    response_rmse = float(np.rad2deg(np.sqrt(corrected.mean())))
    paired = np.rad2deg(np.sqrt(baseline[:, bootstrap].mean(axis=(0, 2))) -
                        np.sqrt(corrected[:, bootstrap].mean(axis=(0, 2))))
    summary = {
        "dataset": f"{ALOHA_ORIGIN}/tree/{ALOHA_REVISION}",
        "sample_hz": round(1 / DT), "fit_episodes": FIT, "validation_episodes": VALIDATE,
        "test_episodes": TEST, "fit_frames": int(sum(len(arrays[i][0]) for i in FIT)),
        "test_frames": int(sum(len(arrays[i][0]) for i in TEST)),
        "baseline_rmse_deg": round(baseline_rmse, 3),
        "model_rmse_deg": round(response_rmse, 3),
        "paired_improvement_ci_deg": np.round(np.percentile(paired, [2.5, 97.5]), 3).tolist(),
        "joints": [
            {**model, "baseline_rmse_deg": round(float(np.rad2deg(np.sqrt(baseline[axis].mean()))), 3),
             "model_rmse_deg": round(float(np.rad2deg(np.sqrt(corrected[axis].mean()))), 3)}
            for axis, model in enumerate(models)
        ],
    }
    json_file(WEB_DATA / "identification.json", summary)
    json_file(WEB_DATA / "response-traces.json", traces, compact=True)
    return summary
