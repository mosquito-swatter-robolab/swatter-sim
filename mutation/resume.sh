set -u
NAME=$1
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
TREE="$(dirname "$MAIN")/$(basename "$MAIN")-mutation-$NAME"
export PATH="$MAIN/.venv/Scripts:$PATH"
cd "$TREE" || exit 1
git checkout -q -- src
SESSION="$MAIN/reports/mutation/$NAME.sqlite"
cosmic-ray exec "mutation/$NAME.toml" "$SESSION"
echo "$NAME survival percent: $(cr-rate "$SESSION")"
git status --short src
date
