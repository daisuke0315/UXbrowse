#!/bin/zsh
set -eu
set -o pipefail
setopt NO_BG_NICE

cd "${0:A:h}"
URL="http://127.0.0.1:5173/"

viewsync_ready() {
  curl --silent --fail --max-time 1 "$URL" 2>/dev/null \
    | grep -F '<title>ViewSync</title>' >/dev/null
}

if viewsync_ready; then
  echo "ViewSyncはすでに起動しています。ブラウザを開きます。"
  open "$URL"
  exit 0
fi

echo "ViewSyncを起動しています…"
python3 -m http.server 5173 --bind 127.0.0.1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

for attempt in {1..40}; do
  if viewsync_ready; then
    open "$URL"
    echo "使用中はこのターミナルを開いたままにしてください。停止は Control＋C です。"
    wait "$SERVER_PID"
    exit $?
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "起動できませんでした。Python 3と、ポート5173の使用状況を確認してください。"
    exit 1
  fi
  sleep 0.25
done

echo "起動できませんでした。サーバーの応答確認がタイムアウトしました。"
exit 1
