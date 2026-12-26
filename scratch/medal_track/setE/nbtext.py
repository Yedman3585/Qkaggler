"""Print markdown cells in full and code cells truncated, plus short text outputs, of a notebook given as argv[1]."""
import json, sys
nb = json.load(open(sys.argv[1], encoding='utf-8'))
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', ''))
    if c['cell_type'] == 'markdown':
        print(f'--- [{i}] md\n{src}')
    else:
        print(f'--- [{i}] code ({len(src)} chars)\n{src[:lim]}')
        for o in c.get('outputs', []):
            t = ''.join(o.get('text', '')) if 'text' in o else ''.join(o.get('data', {}).get('text/plain', ''))
            if t: print(f'    >> {t[:lim]}')
