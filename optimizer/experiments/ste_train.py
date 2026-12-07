"""Train DF-THC angles through an actual brot-bit quantized forward pass.

This is deliberately different from ``adam_train.py``: the objective sees
the decoded vectors obtained from round(theta * 2**(brot-1)), while the
straight-through estimator supplies the continuous gradient to theta.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPT = HERE.parent
sys.path.insert(0, str(OPT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import encode  # noqa: E402
import fastfit  # noqa: E402
from paths import FCIDUMP, SHIFTS, UPPER_ENERGY  # noqa: E402,F401
from dfthc.train_df_thc_sga import Initialize  # noqa: E402


def levels(edges: np.ndarray) -> list[np.ndarray]:
    runs, current, used = [], [], set()
    for t, (p, q) in enumerate(edges):
        if int(p) in used or int(q) in used:
            runs.append(np.asarray(current, dtype=np.int64))
            current, used = [], set()
        current.append(t)
        used.update((int(p), int(q)))
    return runs + [np.asarray(current, dtype=np.int64)]


def decode_theta(theta: jnp.ndarray, edges: np.ndarray) -> jnp.ndarray:
    """Decode theta/pi rows with the verifier's log-depth Givens tree."""
    c, s = jnp.cos(jnp.pi * theta), jnp.sin(jnp.pi * theta)
    u = jnp.zeros((theta.shape[0], edges.max() + 1), dtype=theta.dtype).at[:, 0].set(1.0)
    for ts in levels(edges):
        if len(ts) == 0:
            continue
        p = jnp.asarray(edges[ts, 0])
        q = jnp.asarray(edges[ts, 1])
        up, uq = u[:, p], u[:, q]
        u = u.at[:, p].set(c[:, ts] * up - s[:, ts] * uq)
        u = u.at[:, q].set(s[:, ts] * up + c[:, ts] * uq)
    return u / jnp.linalg.norm(u, axis=1, keepdims=True)


def quantized_ste(theta: jnp.ndarray, brot: int) -> jnp.ndarray:
    scale = 1 << (brot - 1)
    lo, hi = -scale // 2, scale // 2 - 1
    rounded = jnp.clip(jnp.round(theta * scale), lo, hi) / scale
    return theta + jax.lax.stop_gradient(rounded - theta)


def words_to_theta(words: np.ndarray, brot: int) -> np.ndarray:
    """Recover signed-gauge theta/pi from the two-body word table."""
    scale = 1 << (brot - 1)
    # A projector is invariant under a half-turn of an individual Givens
    # angle (the affected vector only changes global sign).  Fold the public
    # 2*scale residue into the signed interval [-scale/2, scale/2).
    signed = ((words + scale // 2) % scale) - scale // 2
    return signed.astype(np.float64) / scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("structure", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=3e-6)
    ap.add_argument("--kappa", type=float, default=5e-5)
    ap.add_argument("--report", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--x64", action="store_true", help="use float64 (may exceed laptop GPU memory)")
    a = ap.parse_args()

    dtype = jnp.float64 if a.x64 else jnp.float32
    ref = Initialize(str(FCIDUMP), UPPER_ENERGY)
    with np.load(SHIFTS) as z:
        frozen = {k: jnp.asarray(z[k], dtype) for k in ("H1_I", "Hsym_lower")}
        shifts = {k: np.asarray(z[k]) for k in ("H1_I", "Hsym_lower")}
    prob = fastfit.problem(ref, frozen, dtype)

    with np.load(a.structure, allow_pickle=False) as z:
        # Keep the source identity shift for downstream refine/refit.  It is
        # not derivable from ``w.sum(axis=1)``: H2_I is an independently
        # optimized offset with shape (R, C).
        source_h2_i = np.asarray(z["H2_I"], np.float64) if "H2_I" in z.files else None
        input_edges = np.asarray(z["tree_edges"], np.int64) if "tree_edges" in z.files else None
        # Prefer an existing word table when present (refined/refit archives
        # also carry a decoded U for diagnostics).
        if "U" in z.files and "words" not in z.files and "angle_words" not in z.files:
            U0 = np.asarray(z["U"], np.float64)
            W0 = np.asarray(z["W"], np.float64)
            R, B, N = U0.shape
            edges = input_edges if input_edges is not None else encode.log_depth_tree(N)
            theta0 = encode.signed_angles(U0.reshape(-1, N), edges)
            source_kind = "continuous"
        else:
            U_orig = np.asarray(z["U"], np.float64) if "U" in z.files else None
            words0 = np.asarray(z["words" if "words" in z.files else "angle_words"], np.int64)
            W0 = np.asarray(z["w" if "w" in z.files else "W"], np.float64)
            R, B, _ = W0.shape
            N = words0.shape[1] + 1 if words0.ndim == 2 else 76
            if words0.shape[0] != R * B:
                words0 = words0[-R * B:]
            edges = input_edges if input_edges is not None else encode.log_depth_tree(N)
            theta0 = words_to_theta(words0, a.brot)
            U0 = np.asarray(encode.decode(np.mod(words0, 1 << a.brot), edges, a.brot), np.float64).reshape(R, B, N)
            source_kind = "quantized-words"
    theta0 = np.clip(theta0, -0.5, 0.5 - 1.0 / (1 << (a.brot - 1)))
    if source_kind == "quantized-words" and U_orig is not None:
        ov = np.abs(np.sum(U0.reshape(-1, N) * U_orig.reshape(-1, N), axis=1))
        print(json.dumps({"word_source_min_overlap": float(ov.min()),
                          "word_source_mean_overlap": float(ov.mean())}), flush=True)

    def objective(params):
        theta, w = params
        tq = quantized_ste(theta, a.brot)
        uq = decode_theta(tq, edges).reshape(R, B, N)
        eps = fastfit.error2(uq, w, prob)
        D = 0.5 * jnp.sum(jnp.sum(jnp.abs(w), axis=1) ** 2 - jnp.sum(w, axis=1) ** 2)
        return eps + a.kappa * D, (eps, D)

    params = (jnp.asarray(theta0, dtype), jnp.asarray(W0, dtype))
    optimizer = optax.inject_hyperparams(optax.adam)(learning_rate=a.lr)
    state = optimizer.init(params)
    value_and_grad = jax.jit(jax.value_and_grad(objective, has_aux=True))

    @jax.jit
    def run_chunk(params, state, lr):
        state.hyperparams["learning_rate"] = lr

        def body(_, carry):
            p, s = carry
            (value, aux), grad = value_and_grad(p)
            updates, s = optimizer.update(grad, s, p)
            return optax.apply_updates(p, updates), s

        params, state = jax.lax.fori_loop(0, a.chunk, body, (params, state))
        (value, aux), _ = value_and_grad(params)
        return params, state, value, aux[0], aux[1]

    t0 = time.time()
    step = 0
    best = float("inf")
    best_params = params
    print(f"start {U0.shape} brot={a.brot} source={source_kind} error_2 is quantized-forward", flush=True)
    (_, (init_eps, init_D)), _ = value_and_grad(params)
    print(json.dumps({"step": 0, "error_2_mHa": 1e3 * float(init_eps),
                      "D": float(init_D), "seconds": time.time() - t0}), flush=True)
    while step < a.steps:
        lr = a.lr * (a.lr_final / a.lr) ** (step / max(a.steps, 1))
        params, state, loss, eps, D = run_chunk(params, state, lr)
        step += a.chunk
        eps_f = float(eps)
        if eps_f < best:
            best, best_params = eps_f, params
        if step % a.report == 0 or step == a.chunk:
            print(json.dumps({"step": step, "error_2_mHa": 1e3 * eps_f,
                              "D": float(D), "best_error_2_mHa": 1e3 * best,
                              "seconds": time.time() - t0}), flush=True)

    theta_best, w_best = (np.asarray(x) for x in best_params)
    # Persist the same quantized forward state that was optimized.  Saving
    # the continuous theta here would quantize a second time in quantize.py
    # and silently produce a different word table.
    tq_best = quantized_ste(jnp.asarray(theta_best, dtype), a.brot)
    U_best = np.asarray(decode_theta(tq_best, edges), dtype=np.float64).reshape(R, B, N)
    w_best = np.asarray(w_best, dtype=np.float64)
    words_best = np.mod(np.rint(np.asarray(tq_best) * (1 << (a.brot - 1))), 1 << a.brot).astype(np.int64)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    h2_i = source_h2_i if source_h2_i is not None else w_best.sum(axis=1)
    np.savez(a.out, words=words_best, w=w_best, brot=a.brot,
             U=U_best, W=w_best, H2_I=h2_i, tree_edges=edges,
             coded=np.asarray([], np.int64), coded2=np.asarray([], np.int64), **shifts)
    print("saved", a.out, "best_error_2_mHa", 1e3 * best, flush=True)


if __name__ == "__main__":
    main()
