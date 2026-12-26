"""Run one of our trusted scripts under `python -I`, with explicit sys.path entries.

Used for checks on downloaded files: -I keeps the current and script directories off sys.path.
    python -I isorun.py DIR1:DIR2 script.py [args...]
"""
import runpy
import sys

sys.path[:0] = [p for p in sys.argv[1].split(':') if p]
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
