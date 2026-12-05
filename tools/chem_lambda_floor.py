"""How far is a chemistry submission's lambda_eff from the floor the verifier's formulas allow?

Read-only.  With the verifier's own definitions (verifiers/dfthcsos/scoreinfra/dfthc_math.py):

    E_gap = c0 + 2*Nn + 0.5*sum(W^2)                    c0 = E_upper - ecore + eta*beta_1 (fixed)
    delta = 2*Lambda - E_gap = -c0 + 2*P + 0.5*sum_rc [(|w_rc|_1 + |W_rc + sum_b w_rbc|)^2 - W_rc^2]

P and Nn are the sums of the positive and |negative| eigenvalues of h1_prime.  Both P and the
bracket are >= 0 (triangle inequality), so delta >= -c0, and with E_gap > 3.914898:

    lambda_eff^2 = E_gap * delta  >=  3.914898 * (-c0)

    python tools/chem_lambda_floor.py RUN/submission.npz [--brot 7]
    python tools/chem_lambda_floor.py submission.zip           # reads dfthcsos/submission.npz inside
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'verifiers'))
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.verify import E_GAP_FLOOR, evaluate_words, load_inputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('submission', type=Path, help='submission.npz with angle_words, or a submission .zip')
    ap.add_argument('--brot', type=int, default=7)
    args = ap.parse_args()

    path = args.submission
    if path.suffix == '.zip':
        folder = tempfile.mkdtemp()
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith('dfthcsos/submission.npz'))
            path = Path(folder) / 'submission.npz'
            path.write_bytes(archive.read(name))
    npz = np.load(path)
    words, edges = npz['angle_words'], npz['tree_edges']
    inputs = load_inputs(os.fspath(path))
    metrics = evaluate_words(inputs, words, edges, args.brot)

    ref, w, W = inputs.ref, inputs.w, inputs.W
    vectors = dm.reconstruct_u_vectors(words / (1 << (args.brot - 1)), edges)
    _, two_body = dm.split_u_vectors(vectors, w)
    X = dm.reconstruct_x(two_body, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1_thc = ref['oei'] - 0.5 * np.einsum('prrq->pq', ref['tei'])
    eigenvalues = np.linalg.eigvalsh(dm.build_h1_prime(h1_thc, inputs.S, inputs.beta_1, ref['electrons'], W, X))
    P = float(eigenvalues[eigenvalues > 0].sum())
    Nn = float(-eigenvalues[eigenvalues < 0].sum())
    c0 = inputs.energy_upper - ref['ecore'] + ref['electrons'] * inputs.beta_1
    bracket = (np.abs(w).sum(1) + np.abs(W + w.sum(1))) ** 2 - W ** 2

    delta = 2 * metrics['Lambda'] - metrics['E_gap']
    floor = float(np.sqrt(E_GAP_FLOOR * -c0))
    print(f"error_1 {1e3 * metrics['error_1']:.6f} mHa  error_2 {1e3 * metrics['error_2']:.6f} mHa")
    print(f"Lambda {metrics['Lambda']:.6f}  E_gap {metrics['E_gap']:.6f}  lambda_eff {metrics['lambda_eff']:.6f}")
    print(f"c0 = E_upper - ecore + eta*beta_1 = {c0:.6f}  (fixed by the verifier)")
    print(f"E_gap = c0 {c0:.3f} + 2*Nn {2 * Nn:.3f} + 0.5*sum W^2 {0.5 * np.sum(W ** 2):.3f}")
    print(f"delta = 2*Lambda - E_gap = {delta:.6f} = -c0 {-c0:.3f} + 2*P {2 * P:.3f}"
          f" + 0.5*sum bracket {0.5 * bracket.sum():.3f}")
    print(f"lambda_eff floor sqrt({E_GAP_FLOOR} * {-c0:.3f}) = {floor:.6f};"
          f" this submission is {100 * (metrics['lambda_eff'] / floor - 1):.3f}% above it")


if __name__ == '__main__':
    main()
