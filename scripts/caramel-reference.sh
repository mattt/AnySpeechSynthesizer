#!/usr/bin/env bash
# Runs Caramel-2's Python code and writes reference values for the tests of the Swift port.
#
# Usage: scripts/caramel-reference.sh dump [directory]
#        scripts/caramel-reference.sh fixtures
#        scripts/caramel-reference.sh audio <texts file> <directory> [voice]
#
# `dump` writes the tensors of whole runs for `mise run test:parity`.
# The default directory is .build/caramel-parity, which Git ignores.
# A directory that this version of the scripts wrote is left as it is, without a download.
# `fixtures` writes the small files in Tests/AnySpeechSynthesizerTests/Caramel/Fixtures again.
# `audio` writes the speech of the Python code for each line of a text file, as WAV files.
#
# The script downloads caramel.py and requirements.txt (60 KB) from Hugging Face at the pinned revision,
# and the Python packages that requirements.txt pins (about 380 MB on disk) from PyPI.
# It checks the digest of both files. It does not download the model:
# the five files must be in the Hugging Face cache, where `mise run prepare:caramel` puts them.
#
# The Python environment and the two files are in a new directory in /tmp,
# which the script removes when it ends. Nothing is installed outside that directory.
# Python runs with -I, so that it does not import from the current directory or the user's site.
#
# The script reads the cache that HF_HUB_CACHE or HF_HOME names, as the package does.
# CARAMEL_WEIGHTS_DIR names another directory with the model's five files.
set -euo pipefail

# The revision of https://huggingface.co/naklecha/caramel-2 that the port was made from.
revision="c9d3330b16626cbbf49339387c67386326aed792"
requirements_sha256="9c2a0dd8b9e11615299a85843f0fbffb88bb5ef3b3fba2925e83b3fb5b1fb9fb"
caramel_sha256="d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"
base="https://huggingface.co/naklecha/caramel-2/resolve/${revision}"
root="$(cd "$(dirname "$0")/.." && pwd)"
reference="${root}/scripts/caramel_reference.py"

usage() {
    sed -n '4,6p' "$0" | sed 's/^# //' >&2
    exit 2
}

sha256_of() {
    shasum -a 256 "$1" | cut -d ' ' -f 1
}

command="${1:-}"
case "${command}" in
    dump)
        output="${2:-${root}/.build/caramel-parity}"
        ;;
    fixtures)
        output="${root}/Tests/AnySpeechSynthesizerTests/Caramel/Fixtures"
        ;;
    audio)
        if [[ $# -lt 3 ]]; then
            usage
        fi
        texts="$2"
        output="$3"
        voice="${4:-caramel-2-female}"
        ;;
    *)
        usage
        ;;
esac

# The dump records the digests of the scripts that wrote it. A dump of other scripts is written again.
stamp="$(sha256_of "${reference}") $(sha256_of "$0")"
if [[ "${command}" == "dump" && -s "${output}/cases.json" && -f "${output}/stamp" ]]; then
    if [[ "$(cat "${output}/stamp")" == "${stamp}" ]]; then
        echo "The reference tensors in ${output} are current."
        exit 0
    fi
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv not found. Install it with: brew install uv" >&2
    exit 1
fi

# The cache is the one that the package uses: HF_HUB_CACHE, or hub under HF_HOME, or ~/.cache/huggingface/hub.
hub="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
weights="${CARAMEL_WEIGHTS_DIR:-${hub}/models--naklecha--caramel-2/snapshots/${revision}}"
for file in config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors; do
    if [[ ! -f "${weights}/${file}" ]]; then
        echo "error: ${weights}/${file} not found. Run: mise run prepare:caramel" >&2
        exit 1
    fi
done

work="$(mktemp -d /tmp/caramel-parity.XXXXXX)"
cleanup() {
    rm -rf "${work}"
}
trap cleanup EXIT

# The downloaded files are in a directory of their own, apart from this repository's scripts.
mkdir "${work}/src"
fetch() {
    local name="$1" expected="$2" actual
    curl --fail --silent --show-error --location --output "${work}/src/${name}" "${base}/${name}"
    actual="$(sha256_of "${work}/src/${name}")"
    if [[ "${actual}" != "${expected}" ]]; then
        echo "error: ${name} has SHA-256 ${actual}, expected ${expected}" >&2
        exit 1
    fi
}
fetch requirements.txt "${requirements_sha256}"
fetch caramel.py "${caramel_sha256}"

uv venv --quiet --python 3.12 "${work}/venv"
uv pip install --quiet --python "${work}/venv/bin/python" --requirement "${work}/src/requirements.txt"

arguments=("${command}" --source "${work}/src/caramel.py" --weights "${weights}" --output "${output}")
if [[ "${command}" == "audio" ]]; then
    arguments+=(--texts "${texts}" --voice "${voice}")
fi
"${work}/venv/bin/python" -I "${reference}" "${arguments[@]}"

if [[ "${command}" == "dump" ]]; then
    echo "${stamp}" >"${output}/stamp"
fi
