#!/bin/bash
# Repair the LP-3DGS rasterizer so it compiles.
#
# THE BUG (upstream, in the published release):
#   LP-3DGS commit 0e97321 "compile error fix" deleted 156 lines from
#   submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu -- the entire
#   `renderCUDA_topk_dt` kernel and its `FORWARD::topk_dt_gaussian` wrapper -- while
#   LEAVING the declaration in forward.h:107 and an unconditional call at
#   rasterizer_impl.cu:1019. The result does not link:
#     undefined symbol: _ZN7FORWARD16topk_dt_gaussianE...
#   Verified against a full (non-shallow) clone, so this is not a clone artifact; the
#   rasterizer is vendored as plain files, not a real submodule, so there is no other
#   commit to check out.
#
# THE REPAIR:
#   Restore the author's own deleted code verbatim from the parent commit a0980b8,
#   appended to the CURRENT forward.cu so that the other change in 0e97321 -- switching
#   important_score / blending_weight_score accumulation to atomicAdd, which is a genuine
#   race fix -- is preserved. Nothing is invented: this is their code at their earlier
#   commit, plus their later fix, which is the only combination that both compiles and
#   reflects their intent.
#
# This is a modification to a competitor's method and must be disclosed in the paper.
# Idempotent: re-running is a no-op.
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/lp3dgs
F=$ROOT/code/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu
UPSTREAM=/tmp/lp3dgs_full          # full clone used to recover the deleted block
GOOD=a0980b8                        # parent of the breaking commit 0e97321

[ -f "$F" ] || { echo "missing $F"; exit 1; }

if grep -q "renderCUDA_topk_dt" "$F"; then
    echo "already repaired: renderCUDA_topk_dt present in forward.cu"
    exit 0
fi

if [ ! -d "$UPSTREAM/.git" ]; then
    echo "recovering upstream clone into $UPSTREAM"
    rm -rf "$UPSTREAM"
    git clone --recursive https://github.com/ASU-ESIC-FAN-Lab/LP-3DGS "$UPSTREAM" >/dev/null 2>&1 \
        || { echo "clone failed"; exit 1; }
fi

REL=submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu
git -C "$UPSTREAM" show "$GOOD:$REL" > /tmp/forward_old.cu || exit 1

# The deleted block is the tail of the old file: the renderCUDA_topk_dt template kernel
# through the closing brace of FORWARD::topk_dt_gaussian. Locate it by symbol rather than
# by hard-coded line numbers so this survives an upstream re-tag.
START=$(grep -n "^template <uint32_t CHANNELS>" /tmp/forward_old.cu | tail -1 | cut -d: -f1)
[ -n "$START" ] || { echo "could not locate kernel start"; exit 1; }
END=$(wc -l < /tmp/forward_old.cu); END=$((END + 1))   # file has no trailing newline

sed -n "${START},${END}p" /tmp/forward_old.cu > /tmp/topk_block.cu
OPEN=$(tr -cd '{' < /tmp/topk_block.cu | wc -c)
CLOSE=$(tr -cd '}' < /tmp/topk_block.cu | wc -c)
[ "$OPEN" -eq "$CLOSE" ] || { echo "extracted block unbalanced ($OPEN vs $CLOSE braces)"; exit 1; }

cp "$F" "$F.orig"
{
    echo ""
    echo "// ---------------------------------------------------------------------------"
    echo "// Restored from LP-3DGS commit $GOOD by lp3dgs/restore_topk_kernel.sh."
    echo "// Upstream commit 0e97321 deleted this kernel but kept its declaration"
    echo "// (forward.h) and an unconditional call (rasterizer_impl.cu), so the released"
    echo "// tree does not link. Code below is the authors' own, unmodified."
    echo "// ---------------------------------------------------------------------------"
    cat /tmp/topk_block.cu
} >> "$F"

echo "repaired $F (backup at forward.cu.orig)"
grep -c "renderCUDA_topk_dt" "$F" | xargs echo "renderCUDA_topk_dt occurrences now:"
