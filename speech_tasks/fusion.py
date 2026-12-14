"""Numerical kernels for matched, nested task expansion.

Use evaluate_split in expansion.py for validated input and split construction.
The raw paths are logits. Final prediction matrices contain probabilities.
"""

import itertools
import json
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score


def logits(p):
    return logit(np.clip(p, 1e-5, 1 - 1e-5))


def auc(y, s):
    return float(roc_auc_score(y, s))


def pair_loss_grad(y, s):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    margin = s[pos, None] - s[None, neg]
    loss = np.logaddexp(0, -margin).mean()
    v = -expit(-margin) / margin.size
    g = np.zeros(len(y))
    g[pos] = v.sum(1)
    g[neg] = -v.sum(0)
    return float(loss), g


def candidate_kernels(y, values):
    positive, negative = values[y == 1], values[y == 0]
    return (
        (positive[:, None, :] > negative[None, :, :])
        + 0.5 * (positive[:, None, :] == negative[None, :, :])
    ).transpose(2, 0, 1)


def bootstrap_choices(y, values, seed):
    kernels = candidate_kernels(y, values)
    np_, nn = int(np.sum(y == 1)), int(np.sum(y == 0))
    rng = np.random.default_rng(seed)
    wp = rng.multinomial(np_, np.full(np_, 1 / np_), 500) / np_
    wn = rng.multinomial(nn, np.full(nn, 1 / nn), 500) / nn
    boot = np.einsum("bi,kij,bj->bk", wp, kernels, wn, optimize=True)
    return np.argmax(boot, axis=1)


def choose_pair(probabilities, labels, token_counts):
    candidates = []
    for subset in itertools.combinations(range(probabilities.shape[1]), 2):
        score = probabilities[:, subset].mean(1)
        burden = float(np.median(token_counts[:, subset].sum(1)))
        candidates.append((auc(labels, score), burden, subset))
    return list(min(candidates, key=lambda r: (-r[0], r[1], r[2]))[2])


MODES = ["individual_state3", "pairwise_state3", "individual_scalar"]


def loss_grad(y, score, mode):
    if mode == "pairwise_state3":
        return pair_loss_grad(y, score)
    weights = np.where(y == 1, 0.5 / np.sum(y == 1), 0.5 / np.sum(y == 0))
    loss = np.sum(weights * (np.logaddexp(0, score) - y * score))
    return float(loss), weights * (expit(score) - y)


class Proposal:
    def __init__(self, mode):
        assert mode in MODES
        self.mode = mode
        self.ridge = 0.05

    def features(self, old, new, previous):
        r = (
            new - np.column_stack([np.ones(len(old)), previous]) @ self.projection
        ) / self.scale
        if self.duplicate:
            r = np.zeros_like(r)
        if self.mode == "individual_scalar":
            return r[:, None]
        return np.column_stack([r, r * np.tanh(old / 2), r / (1 + np.abs(old))])

    def fit(self, y, old, new, previous):
        assert set(np.unique(y)) == {0, 1}
        assert all(np.isfinite(a).all() for a in [old, new, previous])
        x = np.column_stack([np.ones(len(old)), previous])
        penalty = np.eye(x.shape[1])
        penalty[0, 0] = 0
        self.projection = np.linalg.solve(x.T @ x + penalty, x.T @ new)
        self.scale = max(float(np.std(new)), 1.0)
        self.duplicate = any(
            np.array_equal(new, previous[:, j]) for j in range(previous.shape[1])
        )
        f = self.features(old, new, previous)
        self.theta = np.zeros(f.shape[1])
        self.rejected = False

        def objective(t):
            value, grad = loss_grad(y, old + f @ t, self.mode)
            return value + self.ridge * np.dot(t, t) / 2, f.T @ grad + self.ridge * t

        self.initial_loss = objective(self.theta)[0]
        self.final_loss = self.initial_loss
        self.iterations = 0
        if not np.any(f):
            return self
        opt = minimize(
            objective,
            self.theta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-8, "maxls": 40},
        )
        if not opt.success:
            raise RuntimeError(str(opt.message))
        self.iterations = int(opt.nit)
        self.final_loss = objective(opt.x)[0]
        self.rejected = self.final_loss > self.initial_loss + 1e-12
        if not self.rejected:
            self.theta = opt.x
        return self

    def predict(self, old, new, previous):
        if self.rejected or self.duplicate or not np.any(self.theta):
            return old.copy()
        return old + self.features(old, new, previous) @ self.theta

    def dump(self):
        return {
            k: (
                v.tolist()
                if isinstance(v, np.ndarray)
                else v.item() if isinstance(v, np.generic) else v
            )
            for k, v in vars(self).items()
        }

    @classmethod
    def restore(cls, state):
        model = cls(state["mode"])
        for k, v in state.items():
            setattr(model, k, np.array(v) if k in ["projection", "theta"] else v)
        return model


def raw_path(trp, vap, y, pair):
    K = trp.shape[1]
    order = sorted(
        [j for j in range(K) if j not in pair], key=lambda j: (-auc(y, trp[:, j]), j)
    )
    tr, va = logits(trp), logits(vap)
    oldtr, oldva = logits(trp[:, pair].mean(1)), logits(vap[:, pair].mean(1))
    result = [oldva.copy()]
    heads = []
    included = pair.copy()
    for task in order:
        model = Proposal("individual_scalar").fit(
            y, oldtr, tr[:, task], tr[:, included]
        )
        newtr = model.predict(oldtr, tr[:, task], tr[:, included])
        newva = model.predict(oldva, va[:, task], va[:, included])
        contribution = model.features(oldva, va[:, task], va[:, included]) @ model.theta
        assert np.max(np.abs((newva - oldva) - contribution)) < 1e-12
        heads.append({"task": task, "included": included.copy(), "model": model.dump()})
        result.append(newva.copy())
        oldtr, oldva = newtr, newva
        included.append(task)
    return np.column_stack(result), {"pair": pair, "order": order, "heads": heads}


class Adoption:
    def fit(self, old, increment, labels, seed):
        old, increment = np.asarray(old), np.asarray(increment)
        candidates = np.column_stack([old, old + increment])
        winners = bootstrap_choices(labels, candidates, seed)
        self.bootstrap_alpha = float(np.mean(winners == 1))
        proposal = old + self.bootstrap_alpha * increment
        self.training_delta = auc(labels, proposal) - auc(labels, old)
        self.alpha = self.bootstrap_alpha if self.training_delta > 1e-12 else 0.0
        self.rejected = self.alpha == 0.0
        self.seed = int(seed)
        return self

    def predict(self, old, increment=None):
        old = np.asarray(old)
        if self.rejected:
            return old.copy()
        increment = np.asarray(increment)
        assert increment.shape == old.shape
        return old + self.alpha * increment

    def dump(self):
        return self.__dict__.copy()

    @classmethod
    def restore(cls, data):
        model = cls()
        model.__dict__.update(data)
        return model


def score_model_from_middle(mb):
    model = mb["original"].get("score_only", mb["original"])
    return {k: model[k] for k in ["pair", "order", "heads"]}


GRIDS = {
    "convex": [0.0, 0.001, 0.01, 0.1, 1.0],
    "stacking": [0.0001, 0.001, 0.01, 0.1, 1.0],
}


def weights(y):
    return np.where(y == 1, 0.5 / np.sum(y == 1), 0.5 / np.sum(y == 0))


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(weights(y) * (-y * np.log(p) - (1 - y) * np.log1p(-p))))


def objective(kind, x, y, lam, beta):
    w = weights(y)
    if kind == "convex":
        p = x @ beta
        assert np.all(p > 0) and np.all(p < 1)
        d = beta - 1 / x.shape[1]
        value = (
            np.sum(w * (-y * np.log(p) - (1 - y) * np.log1p(-p)))
            + lam * np.dot(d, d) / 2
        )
        grad = x.T @ (w * (p - y) / (p * (1 - p))) + lam * d
    else:
        s = x @ beta
        value = (
            np.sum(w * (np.logaddexp(0, s) - y * s))
            + lam * np.dot(beta[1:], beta[1:]) / 2
        )
        grad = x.T @ (w * (expit(s) - y))
        grad[1:] += lam * beta[1:]
    return float(value), grad


def fit_fusion(kind, tr, y, acquired, lam):
    if kind == "convex":
        x = np.clip(tr[:, acquired], 1e-5, 1 - 1e-5)
        initial = np.full(x.shape[1], 1 / x.shape[1])
        opt = minimize(
            lambda b: objective(kind, x, y, lam, b),
            initial,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(initial),
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda b: b.sum() - 1.0,
                    "jac": lambda b: np.ones(len(b)),
                }
            ],
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        state = {
            "kind": kind,
            "acquired": acquired,
            "lambda": lam,
            "coef": opt.x.tolist(),
        }
        assert np.min(opt.x) > -1e-10 and abs(opt.x.sum() - 1) < 1e-10
    else:
        v = logits(tr[:, acquired])
        mu = v.mean(0)
        sd = v.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        x = np.column_stack([np.ones(len(y)), (v - mu) / sd])
        initial = np.zeros(x.shape[1])
        opt = minimize(
            lambda b: objective(kind, x, y, lam, b),
            initial,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
        )
        state = {
            "kind": kind,
            "acquired": acquired,
            "lambda": lam,
            "coef": opt.x.tolist(),
            "mean": mu.tolist(),
            "sd": sd.tolist(),
        }
    if not opt.success:
        raise RuntimeError((kind, opt.message))
    assert (
        np.isfinite(opt.fun)
        and opt.fun <= objective(kind, x, y, lam, initial)[0] + 1e-9
    )
    state["loss"] = float(opt.fun)
    state["iterations"] = int(opt.nit)
    return state


def predict_fusion(state, prob):
    beta = np.array(state["coef"])
    p = prob[:, state["acquired"]]
    if state["kind"] == "convex":
        return np.clip(p, 1e-5, 1 - 1e-5) @ beta
    x = np.column_stack([np.ones(len(p)), (logits(p) - state["mean"]) / state["sd"]])
    return expit(x @ beta)


def nores_path(trp, vap, y, raw):
    tr, va = logits(trp), logits(vap)
    pair = raw["pair"]
    ts = logits(trp[:, pair].mean(1))
    vs = logits(vap[:, pair].mean(1))
    values = [vs.copy()]
    heads = []
    for h in raw["heads"]:
        task = h["task"]
        scale = max(float(np.std(tr[:, task])), 1.0)
        duplicate = any(np.array_equal(tr[:, task], tr[:, j]) for j in h["included"])
        ft = tr[:, task] / scale
        fv = va[:, task] / scale
        if duplicate:
            ft = np.zeros_like(ft)
            fv = np.zeros_like(fv)

        def obj(t):
            loss, grad = loss_grad(y, ts + ft * t[0], "individual_scalar")
            return loss + 0.025 * t[0] ** 2, np.array([grad @ ft + 0.05 * t[0]])

        opt = minimize(
            obj,
            [0.0],
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-8, "maxls": 40},
        )
        assert opt.success and opt.fun <= obj([0.0])[0] + 1e-12
        theta = float(opt.x[0])
        ts += ft * theta
        vs += fv * theta
        values.append(vs.copy())
        heads.append(
            {
                "task": task,
                "included": h["included"],
                "scale": scale,
                "theta": theta,
                "duplicate": duplicate,
            }
        )
    return np.column_stack(values), {
        "pair": pair,
        "order": raw["order"],
        "heads": heads,
    }


def replay_raw(prob, raw, nores=False):
    logit = logits(prob)
    state = logits(prob[:, raw["pair"]].mean(1))
    vv = [state.copy()]
    for h in raw["heads"]:
        if nores:
            inc = (
                np.zeros(len(prob))
                if h["duplicate"]
                else logit[:, h["task"]] / h["scale"] * h["theta"]
            )
            state += inc
        else:
            state = Proposal.restore(h["model"]).predict(
                state, logit[:, h["task"]], logit[:, h["included"]]
            )
        vv.append(state.copy())
    return np.column_stack(vv)


def adopted(raw, alpha, anchor):
    pp = np.column_stack(
        [
            anchor,
            expit(
                raw[:, 0, None]
                + np.cumsum(np.diff(raw, axis=1) * np.array(alpha), axis=1)
            ),
        ]
    )
    return pp


def technical_checks():
    rng = np.random.default_rng(44)
    y = np.repeat([0, 1], 30)
    p = expit(rng.normal(size=(60, 3)) + y[:, None] * 0.6)
    maxerr = 0.0
    for kind in GRIDS:
        x = (
            np.clip(p, 1e-5, 1 - 1e-5)
            if kind == "convex"
            else np.column_stack([np.ones(60), logits(p)])
        )
        b = (
            np.full(x.shape[1], 1 / x.shape[1])
            if kind == "convex"
            else np.arange(x.shape[1]) * 0.03
        )
        grad = objective(kind, x, y, 0.01, b)[1]
        for j in range(len(b)):
            d = np.zeros(len(b))
            d[j] = 1e-6
            fd = (
                objective(kind, x, y, 0.01, b + d)[0]
                - objective(kind, x, y, 0.01, b - d)[0]
            ) / 2e-6
            maxerr = max(maxerr, abs(fd - grad[j]))
        state = fit_fusion(kind, p, y, [0, 1, 2], 0.01)
        pr = predict_fusion(state, p)
        assert (
            np.isfinite(pr).all()
            and np.max(np.abs(pr - predict_fusion(json.loads(json.dumps(state)), p)))
            < 1e-12
        )
    assert maxerr < 1e-7
    return {"gradient_max_error": maxerr}


def fit_block(b):
    old = b["original"]["outer"]
    K = b["train"].shape[1]
    W = K - 1
    anchor = b["test"][:, old["pair"]].mean(1)
    raw = replay_raw(b["test"], old)
    # Refit original outer heads, so mismatched source/task caches fail here.
    check, model = raw_path(b["train"], b["test"], b["labels"], old["pair"])
    assert model == old and np.max(np.abs(check - raw)) < 1e-12
    nr, nmodel = nores_path(b["train"], b["test"], b["labels"], old)
    nested_nr = np.full((len(b["labels"]), W), np.nan)
    validation = {
        kind: np.full((len(b["labels"]), W - 1, len(grid)), np.nan)
        for kind, grid in GRIDS.items()
    }
    middle_models = []
    for mb in b["middle"]:
        mo = score_model_from_middle(mb)
        at = mb["validation_index"]
        pred, nm = nores_path(mb["train"], mb["validation"], mb["labels"], mo)
        nested_nr[at] = pred
        # Verify fold-local pair/order and labels remain exactly the old procedure.
        order = sorted(
            [j for j in range(K) if j not in mo["pair"]],
            key=lambda j: (-auc(mb["labels"], mb["train"][:, j]), j),
        )
        assert order == mo["order"]
        stored = {"nores": nm, "fusion": {}}
        for kind, grid in GRIDS.items():
            stored["fusion"][kind] = []
            for j in range(W - 1):
                acquired = mo["pair"] + mo["order"][: j + 1]
                ss = []
                for li, lam in enumerate(grid):
                    state = fit_fusion(kind, mb["train"], mb["labels"], acquired, lam)
                    validation[kind][at, j, li] = predict_fusion(
                        state, mb["validation"]
                    )
                    ss.append(state)
                stored["fusion"][kind].append(ss)
        middle_models.append(stored)
    result = {}
    saved = {
        "original": old,
        "nores": nmodel,
        "middle": middle_models,
        "fusion": {},
        "adopters": {},
    }
    for kind, grid in GRIDS.items():
        assert np.isfinite(validation[kind]).all()
        vv = [anchor]
        states = []
        for j in range(W - 1):
            stats = [
                (
                    auc(b["labels"], validation[kind][:, j, i]),
                    -logloss(b["labels"], validation[kind][:, j, i]),
                    lam,
                    i,
                )
                for i, lam in enumerate(grid)
            ]
            best = max(stats)
            lam = best[2]
            state = fit_fusion(
                kind, b["train"], b["labels"], old["pair"] + old["order"][: j + 1], lam
            )
            state["validation_grid"] = [
                dict(lambda_=s[2], auc=s[0], logloss=-s[1]) for s in stats
            ]
            vv.append(predict_fusion(state, b["test"]))
            states.append(state)
        result[kind] = np.column_stack(vv)
        saved["fusion"][kind] = states
    for name, alpha in [
        ("fixed_025", 0.25),
        ("fixed_010", 0.1),
        ("fixed_050", 0.5),
        ("residual_full", 1.0),
    ]:
        result[name] = adopted(raw, [alpha] * (W - 1), anchor)
    result["nores_full"] = adopted(nr, [1.0] * (W - 1), anchor)
    ts = nested_nr[:, 0].copy()
    alpha = []
    heads = []
    for j in range(W - 1):
        h = Adoption().fit(
            ts,
            np.diff(nested_nr, axis=1)[:, j],
            b["labels"],
            b["original"]["adopters"][j]["seed"],
        )
        ts = h.predict(ts, np.diff(nested_nr, axis=1)[:, j])
        heads.append(h.dump())
        alpha.append(h.alpha)
    result["nores_adaptive"] = adopted(nr, alpha, anchor)
    saved["adopters"]["nores_adaptive"] = heads
    saved["adopters"]["score_only"] = b["original"]["adopters"]
    result["score_replay"] = adopted(
        raw, [h["alpha"] for h in b["original"]["adopters"]], anchor
    )
    # Prediction interface checks: only acquired tasks, JSON restoration and singleton invariance.
    saved = json.loads(json.dumps(saved))
    maxerr = 0.0
    checks = 0
    for j in range(W):
        acquired = old["pair"] + old["order"][:j]
        masked = np.full_like(b["test"], np.nan)
        masked[:, acquired] = b["test"][:, acquired]
        for kind in GRIDS:
            pred = (
                anchor
                if j == 0
                else predict_fusion(saved["fusion"][kind][j - 1], masked)
            )
            maxerr = max(maxerr, float(np.max(np.abs(pred - result[kind][:, j]))))
            checks += 1
            if j:
                solo = np.array(
                    [
                        predict_fusion(saved["fusion"][kind][j - 1], masked[i : i + 1])[
                            0
                        ]
                        for i in range(len(masked))
                    ]
                )
                assert np.max(np.abs(pred - solo)) < 1e-12
        for nores in [False, True]:
            rr = saved["nores" if nores else "original"].copy()
            rr["heads"] = rr["heads"][:j]
            rp = replay_raw(masked, rr, nores)
            assert np.max(np.abs(rp - (nr if nores else raw)[:, : j + 1])) < 1e-12
    assert maxerr < 1e-12
    return result, saved, {"max_replay_error": maxerr, "fusion_budget_replays": checks}
