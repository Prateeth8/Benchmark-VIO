#!/usr/bin/env bash
# Repositories and weights of the learned front ends, and the camera-IMU
# calibration code. Safe to run again: nothing is fetched twice.
#
#   bash scripts/get_weights.sh
#
# Into third_party/ (git clones):
#   EfficientLoFTR  https://github.com/zju3dv/EfficientLoFTR   front ends c) and e)
#   OANet           https://github.com/zjhthu/OANet            front end e) (kosha_openvio/oanet.py is its
#                                                              core/oan.py made to run on current PyTorch)
#   RAFT            https://github.com/princeton-vl/RAFT       front end f)
#   kalibr          https://github.com/ethz-asl/kalibr         camera-IMU calibration (needs ROS, see README)
# Weights:
#   Efficient LoFTR  zju-community/efficientloftr from the Hugging Face hub (into its cache), the default backend;
#                    eloftr_outdoor.ckpt from the authors' Google Drive folder -> third_party/EfficientLoFTR/weights/
#                    for the optional backend --eloftr-backend repo
#   OANet            model_v2.tar.gz from the authors' Google Drive            -> weights/oanet/
#   RAFT             models.zip of download_models.sh                          -> third_party/RAFT/models/
# DISK and LightGlue weights are downloaded by kornia on first use (setup_pod.sh does that).
#
# The downloads are kept in $WEIGHTS_CACHE (default /workspace/prateeth/benchmark-vio-weights when
# /workspace/prateeth exists), which survives a pod restart. If Google Drive refuses a download (quota), fetch the
# file by hand from the folder the message names, put it where the message says and run this script again.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TP="$KOSHA/third_party"
if [ -z "${WEIGHTS_CACHE:-}" ]; then
  if [ -d /workspace/prateeth ]; then WEIGHTS_CACHE=/workspace/prateeth/benchmark-vio-weights
  else WEIGHTS_CACHE="$KOSHA/weights/cache"; fi
fi
mkdir -p "$TP" "$WEIGHTS_CACHE" "$KOSHA/weights"
FAILED=()

clone() {  # <url> <folder>
  if [ ! -d "$TP/$2/.git" ]; then
    git clone --depth 1 "$1" "$TP/$2" || FAILED+=("clone of $1")
  fi
}
echo "==> repositories"
clone https://github.com/zju3dv/EfficientLoFTR.git EfficientLoFTR
clone https://github.com/zjhthu/OANet.git OANet
clone https://github.com/princeton-vl/RAFT.git RAFT
clone https://github.com/ethz-asl/kalibr.git kalibr

echo "==> Efficient LoFTR weights"
ELOFTR="$TP/EfficientLoFTR/weights/eloftr_outdoor.ckpt"
ELOFTR_FOLDER="https://drive.google.com/drive/folders/1GOw6iVqsB-f1vmG6rNmdCcgwfB4VZ7_Q"
if [ ! -s "$ELOFTR" ]; then
  cached="$(find "$WEIGHTS_CACHE/eloftr" -name 'eloftr_outdoor.ckpt' -size +1M 2>/dev/null | head -n 1)"
  if [ -z "$cached" ]; then
    "$PYTHON" -m gdown --folder "$ELOFTR_FOLDER" -O "$WEIGHTS_CACHE/eloftr" || true
    cached="$(find "$WEIGHTS_CACHE/eloftr" -name 'eloftr_outdoor.ckpt' -size +1M 2>/dev/null | head -n 1)"
  fi
  if [ -n "$cached" ]; then
    mkdir -p "$(dirname "$ELOFTR")" && ln -sf "$cached" "$ELOFTR"
  else
    FAILED+=("Efficient LoFTR weights: download eloftr_outdoor.ckpt from $ELOFTR_FOLDER to $WEIGHTS_CACHE/eloftr/")
  fi
fi
[ -s "$ELOFTR" ] && echo "    $ELOFTR"

echo "==> OANet weights"
OANET_DIR="$KOSHA/weights/oanet"
OANET="$OANET_DIR/yfcc/essential/sift-2000/model_best.pth"
TARBALL="$WEIGHTS_CACHE/model_v2.tar.gz"
OANET_SHA256="630ce92dccbcdf8d17d3fe7698fdeddf617459672721a9a0642bc64a7240896d"
if [ ! -s "$OANET" ]; then
  [ -s "$TARBALL" ] || "$PYTHON" -m gdown 1bZzlTAr5AsRGzBcBsQx_ULCW8GUPXc6f -O "$TARBALL" || true
  if [ -s "$TARBALL" ]; then
    got="$(sha256sum "$TARBALL" | cut -d' ' -f1)"
    if [ "$got" = "$OANET_SHA256" ]; then
      mkdir -p "$OANET_DIR"
      # the archive holds model/<dataset>/...; drop the leading folder
      tar -xzf "$TARBALL" -C "$OANET_DIR" --strip-components=1 || FAILED+=("OANet weights: could not unpack $TARBALL")
    else
      FAILED+=("OANet weights: $TARBALL has an unexpected checksum ($got); delete it and run again")
    fi
  else
    FAILED+=("OANet weights: download model/model_v2.tar.gz from https://drive.google.com/drive/folders/1qbnrDSXJhnXC0MiZNNqW7vezAHlkBNgo to $TARBALL")
  fi
fi
[ -s "$OANET" ] && echo "    $OANET"

echo "==> RAFT weights"
RAFT="$TP/RAFT/models/raft-things.pth"
if [ ! -s "$RAFT" ]; then
  if [ ! -s "$WEIGHTS_CACHE/raft/models/raft-things.pth" ]; then
    mkdir -p "$WEIGHTS_CACHE/raft"
    ( cd "$WEIGHTS_CACHE/raft" \
      && wget -q --show-progress -O models.zip https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip \
      && unzip -o -q models.zip ) || true
  fi
  if [ -s "$WEIGHTS_CACHE/raft/models/raft-things.pth" ]; then
    mkdir -p "$(dirname "$RAFT")" && ln -sf "$WEIGHTS_CACHE/raft/models/raft-things.pth" "$RAFT"
  else
    FAILED+=("RAFT weights: get raft-things.pth (models.zip of RAFT's download_models.sh, or https://drive.google.com/drive/folders/1sWDsfuZ3Up38EUQt7-JDTT1HcGHuJgvT) to $WEIGHTS_CACHE/raft/models/")
  fi
fi
[ -s "$RAFT" ] && echo "    $RAFT"

if [ ${#FAILED[@]} -gt 0 ]; then
  echo; echo "get_weights.sh: NOT COMPLETE:" >&2
  printf '  - %s\n' "${FAILED[@]}" >&2
  echo "The front ends whose files are there still run (klt, disk and disk_magsac need none of these)." >&2
  exit 1
fi

echo "==> loading the three networks (CPU)"
( cd "$KOSHA" && "$PYTHON" - <<'PYEOF'
import sys, traceback
import torch

count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
failed = []

def check(name, load):
    try:
        print(f"    {name}: {load()}")
    except Exception:
        traceback.print_exc()
        print(f"    {name}: FAILED (see above)")
        failed.append(name)

def oanet():
    from kosha_openvio.oanet import default_weights_path, load_oanet
    return f"{count(load_oanet()):.2f} M parameters from {default_weights_path()}"

def eloftr(backend):
    import os
    os.environ["ELOFTR_BACKEND"] = backend
    from kosha_openvio.eloftr import SemiDenseMatcher
    matcher = SemiDenseMatcher(device="cpu")
    # one forward pass on a small textured image pair: an import can succeed and the first call still fail
    g = torch.Generator().manual_seed(0)
    image = torch.nn.functional.interpolate(torch.rand(1, 1, 30, 40, generator=g), size=(240, 320), mode="bicubic").clamp(0, 1)
    m = matcher.match([(image, torch.roll(image, shifts=(4, 6), dims=(2, 3)))])[0]
    return f"{count(matcher.model):.2f} M parameters, forward pass ok ({len(m.p0)} matches on a test pair)"

def raft():
    from kosha_openvio.frontend_raft import load_raft, weights_path
    model = load_raft("cpu", False)
    image = torch.rand(1, 3, 128, 160) * 255.0
    with torch.no_grad():
        _, flow = model(image, torch.roll(image, shifts=(2, 3), dims=(2, 3)), iters=4, test_mode=True)
    return f"{count(model):.2f} M parameters from {weights_path()}, forward pass ok (flow {tuple(flow.shape)})"

print(f"    torch {torch.__version__}")
check("OANet", oanet)
check("Efficient LoFTR (Hugging Face port, the default)", lambda: eloftr("hf"))
check("RAFT", raft)
needed = list(failed)
check("Efficient LoFTR (authors' repository, optional: --eloftr-backend repo)", lambda: eloftr("repo"))
if needed:
    sys.exit("could not load: " + ", ".join(needed))
if failed:
    print("    note: the optional repository backend does not load; the default backend is used")
PYEOF
) || { echo "get_weights.sh: a network could not be loaded (see above); the other front ends still run" >&2; exit 1; }
echo "weights OK"
