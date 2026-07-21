#!/bin/bash
# Report which parts of the workspace are close to the CSCS scratch purge.
#
# Policy (docs.cscs.ch/storage/filesystems): files under /capstor/scratch/cscs/$USER
# that have NOT BEEN ACCESSED for 30 days are deleted automatically. No backups.
# This filesystem already destroyed the litegs and minisplatting conda envs on
# 2026-07-21, which is what prompted this script.
#
# This is a REPORT ONLY. It does not touch anything. Use it to decide what to move
# to STORE / git and what to let go.
#
# Usage: bash scratch_expiry_audit.sh [days_warning]   (default 7)
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou
WARN="${1:-7}"
CUT=$((30 - WARN))

echo "=== CSCS scratch expiry audit  ($(date '+%Y-%m-%d %H:%M')) ==="
echo "policy: deleted after 30 days without ACCESS; flagging items unread for >= ${CUT}d"
echo

# Per-top-level-dir: count files already past the warning threshold, and the oldest atime.
for d in "$ROOT"/workspace/jiayi_3dgs/* "$ROOT"/envs/* "$ROOT"/data/*; do
    [ -e "$d" ] || continue
    name=${d#$ROOT/}
    # -atime +N == not accessed in more than N days
    n=$(find "$d" -type f -atime +$CUT 2>/dev/null | head -20000 | wc -l)
    tot=$(find "$d" -type f 2>/dev/null | head -20000 | wc -l)
    [ "$tot" -eq 0 ] && continue
    if [ "$n" -gt 0 ]; then
        oldest=$(find "$d" -type f -printf '%A@\n' 2>/dev/null | sort -n | head -1)
        days=$(python3 -c "import time,sys; print(int((time.time()-float(sys.argv[1]))/86400))" "$oldest" 2>/dev/null || echo "?")
        pct=$((100 * n / tot))
        printf "  AT RISK  %-52s %6d/%-6d files (%2d%%) unread; oldest %sd\n" "$name" "$n" "$tot" "$pct" "$days"
    fi
done

echo
echo "=== what is already safe elsewhere ==="
for g in workspace/jiayi_3dgs/cvpr2027_adp workspace/jiayi_3dgs/LiteGS_forked; do
    p="$ROOT/$g"
    [ -d "$p/.git" ] || continue
    remote=$(git -C "$p" remote get-url origin 2>/dev/null || echo "no remote")
    dirty=$(git -C "$p" status --porcelain 2>/dev/null | wc -l)
    echo "  $g -> $remote"
    [ "$dirty" -gt 0 ] && echo "      WARNING: $dirty uncommitted path(s); those exist ONLY on scratch"
done

cat <<'EOF'

=== triage guidance ===
  reproducible, let it expire : conda envs (rebuild: build_adaptive_envs.sh +
                                install_extra_deps.sh), baseline git clones, build dirs
  re-downloadable             : data/ (mipnerf360, tanks_and_temples, deep_blending,
                                matrixcity, mill19) -- public datasets
  EXPENSIVE to regenerate     : */output/*.ply model checkpoints (GPU-hours)
  IRREPLACEABLE, tiny         : cvpr2027_adp/results/*.csv, figs/src/*.py, tables/*.tex
                                -> these belong in git; commit and push them
EOF
