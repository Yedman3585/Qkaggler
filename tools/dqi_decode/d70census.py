"""Run Syed's D70 (paired-plain) builder in --census mode: per-stage static T without emitting the circuit.
Derived from dqi_generator/emit.py (Apache-2.0); adds --census, drops --out/--expected-raw-T."""
import argparse, importlib.abc, importlib.util, os, sys, types, json
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--tree', required=True, type=Path); p.add_argument('--receipt', required=True, type=Path)
p.add_argument('--gen', required=True, type=Path); p.add_argument('--variant', default='plain'); a = p.parse_args()
root = a.tree.resolve(); d69 = root / 'antigravity_dqi_d69_own_20261119'; builder = root / 'dqi_laneB_middle_arch/src/d70_laneB_builder.py'
sys.path.extend(json.loads(os.environ.get('DQI_HOST_PATHS', '[]')))
engine = importlib.util.find_spec('kickmix'); assert engine and engine.origin
class InstalledFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        return importlib.util.spec_from_file_location('kickmix', engine.origin) if fullname == 'kickmix' else None
m = types.ModuleType('mac_run'); m.DarwinKickmixFinder = InstalledFinder; sys.modules['mac_run'] = m
source = builder.read_text().replace('Path("/Users/asad.ali/Quantum-Kaggle/research/antigravity_dqi_d69_own_20261119")', repr(d69).replace('PosixPath(', 'Path(')).replace('D69_WS / "results" / "d69_elliptic_remaining.json"', 'D69_WS / "results_receipts" / "d69_elliptic_remaining.json"')
parts = '61A,62A,62B,62C,63A,65A,66A,66B,67A,67B,68A,68B,P4B,P4O,P4P,P4R,P4S,P4V,P4AD,P4AE,P4AI,P4BL,P4BM,P4BN,69H,69I,ALL183,70B1,70B2,70B3,70B4,70B5,70B6'
sys.argv = [str(builder), '--parts', parts, '--census', '--receipt', str(a.receipt.resolve())]
if a.variant in ('defer', 'head', 'plain'):
    sys.path.insert(0, str(a.gen.resolve()))
    anchor = '        import d70_laneB_upgrades as D70\n'; assert source.count(anchor) == 1
    ext = ''
    if a.variant == 'plain':
        ext += '        from retained_head import install as _install_head\n        _install_head(D70)\n        from retained_head import install_deferred as _install_debt\n        env._new_bulk_debt = _install_debt(D70)\n'
    source = source.replace(anchor, anchor + ext)
if a.variant == 'plain':
    marker = '        with ctx_183 as c183, ctx_70b1, ctx_70b2, ctx_70b6, ctx_70a, ctx_70b7:\n'; assert source.count(marker) == 1
    source = source.replace(marker, marker + '            from plain_pairs import install as _install_pairs\n            _install_pairs(D70,[])\n')
exec(compile(source, str(builder), 'exec'), dict(__file__=str(builder), __name__='__main__'))
