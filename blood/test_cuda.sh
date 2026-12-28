#!/usr/bin/env bash
# Blood 0.0.21 builds native tests on demand and has no test runner option.
# Interpose on its final link so only the test executables hold the GPU lock.
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export BLOOD_TEST_CC=clang BLOOD_NO_VERDICT_CACHE=1
GB_CLANG=$(command -v clang)
GB_LINKER=$(command -v ld.lld)
GB_TEST_DIR=$(mktemp -d)
export GB_CLANG GB_LINKER GB_TEST_DIR
trap 'rm -rf "$GB_TEST_DIR"' EXIT

cat >"$GB_TEST_DIR/clang" <<'CLANG'
#!/usr/bin/env bash
exec "$GB_CLANG" -B"$GB_TEST_DIR" "$@"
CLANG

cat >"$GB_TEST_DIR/ld.lld" <<'LINK'
#!/usr/bin/env bash
set -euo pipefail
"$GB_LINKER" "$@"
# Blood passes -o last for both single and grouped test binaries.
dest="${!#}"
if [[ ${@: -2:1} != -o || ! -f "$dest" || ! -x "$dest" ]]; then
    echo 'Unexpected Blood test linker arguments' >&2
    exit 1
fi
exe=$(mktemp "$GB_TEST_DIR/runner-XXXXXXXX")
mv "$dest" "$exe"
printf '#!/usr/bin/env bash\nexec flock /tmp/t3-gb10-gpu.lock %q "$@"\n' "$exe" > "$dest"
chmod +x "$dest"
LINK
chmod +x "$GB_TEST_DIR/clang" "$GB_TEST_DIR/ld.lld"
PATH="$GB_TEST_DIR:$PATH" blood test -k 'gbxcule_cuda.' --timeout 60
