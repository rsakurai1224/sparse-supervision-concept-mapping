#!/bin/bash
set -euo pipefail

feat_model=("bgem3dense" "umlsbert" "openai" "clinicalbert" "clinicalmodernbert" "BCmodernbertST" "modernbertST1" "modernbertST2")
alpha=(0.00) #(0.10 0.50 0.90)
rho=(0.1 1 10 50)
epsilon=(1e-05 1e-04 1e-03 1e-02) # 1e-01 5e-01)

#date=20260420
#mkdir -p output${date}
mkdir -p output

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
  local a="$1" r="$2" e="$3" f="$4" gpu="$5"

  #local outputdir="output${date}/alpha${a}_rho${r}_eps${e}"
  local outputdir="output/alpha${a}_rho${r}_eps${e}"
  local filename="Informa_${f}_features_to_GWAScatalog_${f}_features"
  mkdir -p "$outputdir"

  echo "[START] gpu=${gpu} a=${a} r=${r} e=${e} f=${f}"

  CUDA_VISIBLE_DEVICES="$gpu" python fugw_cpu_v7.py \
    -ff1 "input/feat/Informa_${f}_features.csv" \
    -ff2 "input/feat/GWAScatalog_${f}_features.csv" \
    -fg1 "input/dist/Informa_${f}_dist.csv" \
    -fg2 "input/dist/GWAScatalog_${f}_dist.csv" \
    -a "$a" -r "$r" -e "$e" \
    --device "cuda:0" \
    --output_dir "output" \
    --trait_name_dir "input/Informa_trait_dic.tsv"

  python fugw_extract_1to1.py \
    --pkl "${outputdir}/${filename}.pkl" \
    --out_csv "${outputdir}/${filename}.csv" \
    --src_labels "input/Informa_trait_dic.tsv" \
    --tgt_labels "input/GWAScatalog_trait_dic.tsv"

  echo "[DONE ] gpu=${gpu} a=${a} r=${r} e=${e} f=${f}"
}

# --- Submit jobs: wait until a GPU becomes available ---
pids=()

for a in "${alpha[@]}"; do
  for r in "${rho[@]}"; do
    for e in "${epsilon[@]}"; do
      for f in "${feat_model[@]}"; do
        #if [[ $(bc <<< "$r <= 50") -eq 1 ]]; then
        #  case "$e" in
        #    1e-06|1e-05|1e-04|1e-03|1e-02)
        #    continue
        #    ;;
        #  esac
        #fi
        
        # Acquire one available GPU (blocks if none are free)
        read -r gpu <&9
        echo "[ACQUIRE] got gpu=${gpu}" >&2

        (
          # Always return GPU to the pool even if the job fails
          set +e
          run_one "$a" "$r" "$e" "$f" "$gpu"
          status=$?
          printf '%s\n' "$gpu" >&9
          exit $status
        ) &

        pids+=("$!")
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
