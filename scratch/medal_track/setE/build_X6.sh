#!/bin/bash
# build_X6.sh (26.12): sets X6 and D6 = X5 / D5 with invsqrt c7a2d44f (4638f8b9 + pair-A record-parity carry reuse,
# invphase/parA_parity.py; official PASS 58,583.96889975344).  Usage: bash build_X6.sh  (WSL)
set -e
PY=/mnt/c/Users/user/Desktop/quantum_kaggle/.venv-linux/bin/python
SUB=/mnt/c/Users/user/Desktop/quantum_kaggle/submissions
C=/mnt/c/Users/user/Desktop/quantum_kaggle/Qkaggler/scratch/medal_track/setE/compose.py
X5=$SUB/submission_X5_316cpub_9146_kt_4638.zip
D5=$SUB/submission_D5_a217rh1_9146_kt_4638.zip
INV=$HOME/ds/parA/inv_parA.zip
CHEM="dfthcsos/angle_k_0.kmb=$X5:d15f5d0be52f128f dfthcsos/angle_k_1.kmb=$X5:cc96d6dc60e965da
dfthcsos/angle_k_10.kmb=$X5:d3134533aedc61a2 dfthcsos/angle_k_11.kmb=$X5:cf6b072fdcaa4f20
dfthcsos/angle_k_12.kmb=$X5:e636005cd1b1e8bd dfthcsos/angle_k_13.kmb=$X5:fcad759b75eb2c52
dfthcsos/angle_k_14.kmb=$X5:5d2651f3e403a62e dfthcsos/angle_k_2.kmb=$X5:26ec1188a84423ed
dfthcsos/angle_k_3.kmb=$X5:f57c0715f8e7c9cc dfthcsos/angle_k_4.kmb=$X5:a25b751cdbbbe49e
dfthcsos/angle_k_5.kmb=$X5:cdc41c39c6b7ae08 dfthcsos/angle_k_6.kmb=$X5:38cdaa9a22cf07e5
dfthcsos/angle_k_7.kmb=$X5:737ee23dbeac0581 dfthcsos/angle_k_8.kmb=$X5:f283ebf12bbf2269
dfthcsos/angle_k_9.kmb=$X5:d4b2a37a6e32909d dfthcsos/submission.npz=$X5:91462ab8950cf54f"
$PY -I $C $SUB/submission_X6_316cpub_9146_kt_parA.zip dqi.kmb=$X5:316ce3d9772dc7c6 $CHEM invsqrt.kmb=$INV:c7a2d44fede61597
$PY -I $C $SUB/submission_D6_a217rh1_9146_kt_parA.zip dqi.kmb=$D5:f4a863fb2ebf3955 $CHEM invsqrt.kmb=$INV:c7a2d44fede61597
