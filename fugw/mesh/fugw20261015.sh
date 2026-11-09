#!/bin/bash
set -euo pipefail

#feat_model=("bgem3dense" "umlsbert" "openai")
alpha=(0.00 0.10 0.50 0.90)
rho=(0.1 1 10 50)
epsilon=(1e-02 1e-03 1e-04 1e-05)

#INPUTDIR="input/openai"
#OUTDIR="output/openai"
INPUTDIR="input/bgem3"
OUTDIR="output/bgem3"
mkdir -p $OUTDIR
index=("truepairs1_0" "truepairs0_8" "truepairs0_6" "truepairs0_4" "truepairs0_2")

# GPU IDs to use (values passed to CUDA_VISIBLE_DEVICES)
GPUS=(1 2 3)

# --- Create a GPU pool (FD-based FIFO, robust version) ---
fifo="$(mktemp -u)"
mkfifo "$fifo"

# Open FIFO on file descriptor 9 (read/write)
exec 9<> "$fifo"
# The FIFO file itself can be removed; FD 9 keeps it alive
rm -f "$fifo"

cleanup() {
  # Close FD 9 on exit
  exec 9>&- || true
}
trap cleanup EXIT

# Preload GPU IDs into the pool
for g in "${GPUS[@]}"; do
  printf '%s\n' "$g" >&9
done

run_one() {
  local a="$1" r="$2" e="$3" gpu="$4" i="$5"
  # --out_csv "output/alpha0.50_rho0.1_eps1e-04/feat1_to_feat2.csv" 
  local outputdir="${OUTDIR}/alpha${a}_rho${r}_eps${e}"
  local filename="feat_source_${i}_to_feat_target_${i}"
  local pkl="${outputdir}/${filename}.pkl"
  local csv="${outputdir}/${filename}.csv"
  mkdir -p "$outputdir"

  # Nonempty files can still be truncated after an interrupted write.
  if [[ -e "$pkl" ]]; then
    if python - "$pkl" <<'PY'
import pickle
import sys

with open(sys.argv[1], "rb") as f:
    try:
        results = pickle.load(f)
    except (pickle.UnpicklingError, EOFError) as exc:
        print(f"[INVALID] {sys.argv[1]}: {exc}", file=sys.stderr)
        sys.exit(2)
if not isinstance(results, dict) or not all(
    key in results for key in ("pi", "M_source", "C_source")
):
    print(f"[INVALID] {sys.argv[1]}: missing result fields", file=sys.stderr)
    sys.exit(2)
PY
    then
      :
    else
      local validation_status=$?
      # Environment/import/I/O errors do not prove that the pickle is corrupt.
      [[ "$validation_status" -eq 2 ]] || return "$validation_status"
      # Preserve the original for inspection and force computation again.
      local corrupt_path="${pkl}.corrupt.$(date +%s%N)"
      mv -- "$pkl" "$corrupt_path" || return 1
      echo "[REBUILD] preserved invalid pickle: ${corrupt_path}" >&2
    fi
  fi

  if [[ -s "$pkl" && -s "$csv" ]]; then
    echo "[SKIP ] completed: ${csv}"
    return 0
  fi

  echo "[START] gpu=${gpu} a=${a} r=${r} e=${e} i=${i}"

  if [[ ! -s "$pkl" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" python fugw_cpu_v8.py \
    -ff1 "${INPUTDIR}/feat_source_${i}.csv" \
    -ff2 "${INPUTDIR}/feat_target_${i}.csv" \
    -fg1 "${INPUTDIR}/dist_source_${i}.csv" \
    -fg2 "${INPUTDIR}/dist_target_${i}.csv" \
    -a "$a" -r "$r" -e "$e" \
    --device "cuda:0" \
    --output_dir "$OUTDIR" || return 1
    [[ -s "$pkl" ]] || { echo "[ERROR] Missing or empty result: ${pkl}" >&2; return 1; }
  else
    echo "[REUSE] ${pkl}"
  fi

  python fugw_extract_1to1.py \
    --pkl "$pkl" \
    --out_csv "$csv" \
    --src_labels "${INPUTDIR}/index_source_${i}.csv" \
    --tgt_labels "${INPUTDIR}/index_target_${i}.csv" \
    --label_col 0 || return 1
  [[ -s "$csv" ]] || { echo "[ERROR] Missing or empty result: ${csv}" >&2; return 1; }

  echo "[DONE ] gpu=${gpu} a=${a} r=${r} e=${e} i=${i}"
}

# --- Submit jobs: wait until a GPU becomes available ---
pids=()

for a in "${alpha[@]}"; do
  for r in "${rho[@]}"; do
    for e in "${epsilon[@]}"; do
#      for f in "${feat_model[@]}"; do
      for i in "${index[@]}"; do        
        # Acquire one available GPU (blocks if none are free)
        read -r gpu <&9
        echo "[ACQUIRE] got gpu=${gpu}" >&2

        (
          # Always return GPU to the pool even if the job fails
          set +e
          run_one "$a" "$r" "$e" "$gpu" "$i"
          status=$?
          printf '%s\n' "$gpu" >&9
          exit $status
        ) &

        pids+=("$!")
#        done  
      done
    done
  done
done

# Wait for all jobs; report failure if any job failed
rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done

if [ "$rc" -ne 0 ]; then
  echo "Some jobs failed."
  exit 1
fi

echo "Done!"
