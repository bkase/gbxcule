# Sourced by the two live builds. The CLI and stock builds do not use
# generated artifacts or require a local ROM.
sm83_flags=()
sm83_mode=${GBXCULE_STATIC_RECOMPILER:-0}
for arg in "$@"; do
    case "$arg" in
        -DGBXCULE_STATIC_RECOMPILER=*) sm83_mode=${arg#*=} ;;
        -DGBXCULE_STATIC_RECOMPILER) sm83_mode=1 ;;
    esac
done
case "$sm83_mode" in
    0) ;;
    1)
        uv run --no-sync python -m tools.sm83_recompiler
        sm83_flags=(-DGBXCULE_STATIC_RECOMPILER=1 -I"$PWD/target/generated")
        ;;
    *) echo 'GBXCULE_STATIC_RECOMPILER must be 0 or 1' >&2; exit 2 ;;
esac
