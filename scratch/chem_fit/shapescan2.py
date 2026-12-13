from shapecost import cost
print('RC~405 family: overall(T,Q) by R x B')
Bs = (63, 79, 95, 111, 127, 143, 159, 191)
print('  R   C  ' + ' '.join(f'{B:>14d}' for B in Bs))
for R in (5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 18, 20, 27):
    C = round(405 / R)
    cells = []
    for B in Bs:
        c = cost(R, B, C)
        cells.append(f'{c["overall"]:6.2f}({c["T"]:5.0f},{c["Q"]:3d})' if c else ' ' * 14)
    print(f'{R:3d} {C:3d}  ' + ' '.join(f'{x:>14s}' for x in cells))
print()
for R, B, C in [(9,127,45),(9,127,40),(8,127,45),(9,111,45),(9,95,45),(9,79,45),(9,63,45),(10,95,41),(12,79,34),(15,63,27),(9,143,45),(9,127,50)]:
    c = cost(R, B, C); print(R, B, C, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()})
