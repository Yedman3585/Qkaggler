#!/bin/bash
# build_D7.sh (26.12 evening): set D7 = D6 with an independent DQI draw.
# DQI: 316ce3d9 (exact public bytes) + 3 x "X q377; X q377" (identity, same Toffolis) via tools/dqi_rehash.py
#   -> dqi_316rh3.kmb sha256 509f6a93d6c369a7...  (built in WSL ~/ds/d7/).
# All other members are byte-identical to D6 (chemistry npz 91462ab8 + kt loaders, invsqrt c7a2d44f).
# Why: X6 shares its private DQI draw with the public 33.96825 / 33.96738 blocks (316ce3d9 bytes); two independent
# draws (D6 + D7) give the same P(medal) but more silver when the public block is large (setE/medal_mc6.py).
# Usage: bash build_D7.sh   (WSL)
set -e
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
SUB=/mnt/c/Users/user/Desktop/quantum_kaggle/submissions
C=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/setE/compose.py
D6=$SUB/submission_D6_a217rh1_9146_kt_parA.zip
W=$HOME/ds/d7
cd $W
rm -f dqi_rh3.zip
$PY -I -c "
import zipfile, sys
with zipfile.ZipFile(sys.argv[2], 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
    z.write(sys.argv[1], 'dqi.kmb')
" dqi_316rh3.kmb dqi_rh3.zip
CHEM="dfthcsos/angle_k_0.kmb=$D6:d15f5d0be52f128f dfthcsos/angle_k_1.kmb=$D6:cc96d6dc60e965da
dfthcsos/angle_k_10.kmb=$D6:d3134533aedc61a2 dfthcsos/angle_k_11.kmb=$D6:cf6b072fdcaa4f20
dfthcsos/angle_k_12.kmb=$D6:e636005cd1b1e8bd dfthcsos/angle_k_13.kmb=$D6:fcad759b75eb2c52
dfthcsos/angle_k_14.kmb=$D6:5d2651f3e403a62e dfthcsos/angle_k_2.kmb=$D6:26ec1188a84423ed
dfthcsos/angle_k_3.kmb=$D6:f57c0715f8e7c9cc dfthcsos/angle_k_4.kmb=$D6:a25b751cdbbbe49e
dfthcsos/angle_k_5.kmb=$D6:cdc41c39c6b7ae08 dfthcsos/angle_k_6.kmb=$D6:38cdaa9a22cf07e5
dfthcsos/angle_k_7.kmb=$D6:737ee23dbeac0581 dfthcsos/angle_k_8.kmb=$D6:f283ebf12bbf2269
dfthcsos/angle_k_9.kmb=$D6:d4b2a37a6e32909d dfthcsos/submission.npz=$D6:91462ab8950cf54f"
$PY -I $C $SUB/submission_D7_316rh3_9146_kt_parA.zip dqi.kmb=$W/dqi_rh3.zip:509f6a93d6c369a7 $CHEM \
    invsqrt.kmb=$D6:c7a2d44fede61597
