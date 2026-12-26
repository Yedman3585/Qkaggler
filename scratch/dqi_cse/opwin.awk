# opwin.awk (26.12): print kmx lines around given dqisim op indices (ops = non-empty lines that are not REGISTER /
# APPEND_TO_REGISTER, numbered from 0 as in tools/dqisim.cpp compile).
#   awk -v T="118297191,152558930" -v B=30 -v A=10 -f opwin.awk circuit.kmx
BEGIN { n = split(T, t, ","); for (i = 1; i <= n; i++) { lo[i] = t[i] - B; hi[i] = t[i] + A }; op = 0; maxhi = 0
        for (i = 1; i <= n; i++) if (hi[i] > maxhi) maxhi = hi[i] }
NF == 0 { next }
$1 == "REGISTER" || $1 == "APPEND_TO_REGISTER" { next }
{ for (i = 1; i <= n; i++) if (op >= lo[i] && op <= hi[i]) { printf "%s%d\t%s\n", (op == t[i] ? "*" : " "), op, $0; break }
  op++; if (op > maxhi) exit }
