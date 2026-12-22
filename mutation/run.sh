set -u
NAME=$1
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
TREE="$(dirname "$MAIN")/$(basename "$MAIN")-mutation-$NAME"
export PATH="$MAIN/.venv/Scripts:$PATH"
cd "$TREE" || exit 1
mkdir -p "$MAIN/reports/mutation"
SESSION="$MAIN/reports/mutation/$NAME.sqlite"
rm -f "$SESSION"
cosmic-ray init "mutation/$NAME.toml" "$SESSION" || exit 1
cosmic-ray baseline "mutation/$NAME.toml" || { echo "baseline failed for $NAME"; exit 1; }
cosmic-ray exec "mutation/$NAME.toml" "$SESSION"
echo "$NAME survival percent: $(cr-rate "$SESSION")"
git -C "$TREE" status --short src
