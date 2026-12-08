"""Write the invsqrt verifier's target phase and tolerance for every x (units of 2^-64 turns) for tools/invsim.cpp.

    PYTHONPATH=kickmix:verifiers python tools/invsim_ref.py ref.bin

Format: u64 max_x, then target u64[max_x], then tol u64[max_x] (x = 1..max_x).
"""
import sys

import numpy as np

from invsqrt import verify_submission_invsqrt as V


def main():
    spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
    target, tol = V.reference_values(spec, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    with open(sys.argv[1], 'wb') as f:
        np.array([spec.max_x], dtype=np.uint64).tofile(f)
        target.astype(np.uint64).tofile(f)
        tol.astype(np.uint64).tofile(f)
    print('max_x', spec.max_x, 'tol(max_x)', int(tol[-1]), 'tol(1)', int(tol[0]))


if __name__ == '__main__':
    main()
