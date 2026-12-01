#!/bin/sh
# Pin the actual native binary+libraries for the whole experiment.
set -eu
if [ "$#" -ne 2 ] || [ ! -r "$1" ] || [ ! -r "$2" ]; then
    echo "Usage: run-pinned-linux.sh CAMERA.yaml VOCABULARY.fbow" >&2
    exit 2
fi
case "${STELLA_RUNTIME_IMAGE:-}" in
    sha256:*) ;;
    *) echo "Set STELLA_RUNTIME_IMAGE to the full local Docker image ID" >&2; exit 2 ;;
esac
case "${STELLA_RUNTIME_IMAGE#sha256:}" in
    *[!0123456789abcdef]*|'') echo "Invalid Docker image ID" >&2; exit 2 ;;
esac
[ "${#STELLA_RUNTIME_IMAGE}" -eq 71 ] || { echo "Truncated Docker image ID" >&2; exit 2; }
exec docker run --rm --pull=never -i --network none -e OMP_NUM_THREADS=2 \
    -v "$1:/input/camera.yaml:ro" -v "$2:/input/orb_vocab.fbow:ro" \
    "$STELLA_RUNTIME_IMAGE" /input/camera.yaml /input/orb_vocab.fbow
