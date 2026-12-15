#!/bin/bash
# simgui.py を単独で動く macOS アプリ (.app) にまとめる。
# Intel でも Apple Silicon でも、「そのマシン自身のアーキテクチャ」の .app ができる。
#   使い方:  cd Chaos/build_app && ./build.sh
#   結果:    Chaos/3体問題シミュレータ_<arch>.app   (arch = arm64 または x86_64)
# 注意: Apple Silicon 版は、arm64 の Mac で、arm64 ネイティブの Python 3 を使って実行すること。
#       (Intel 版 Python は x86_64 の .app しか作れない。確認: python3 -c "import platform;print(platform.machine())")
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/../simgui.py"
ARCH="$(uname -m)"
NAME="3体問題シミュレータ"
VENV="$HERE/venv_$ARCH"                 # アーキ別に専用 venv を作る (既存の ../../venv は触らない)
PY="${PYTHON:-python3}"

if [ "$("$PY" -c 'import platform;print(platform.machine())')" != "$ARCH" ]; then
  echo "Python のアーキテクチャが $ARCH ではありません。arm64 ネイティブの Python を PYTHON= で指定してください。" >&2
  exit 1
fi

[ -d "$VENV" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade numpy matplotlib pywebview pyinstaller imageio-ffmpeg

# 単独で動く静的ビルドの ffmpeg (imageio-ffmpeg が、そのアーキ用のものを持ってくる)。
# Homebrew の ffmpeg は外部 dylib に依存するので同梱しないこと。
FF="$("$VENV/bin/python" -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
cp "$FF" "$HERE/ffmpeg_$ARCH"
file "$HERE/ffmpeg_$ARCH"

cd "$HERE"
rm -rf "dist_$ARCH" "work_$ARCH"
"$VENV/bin/pyinstaller" --noconfirm --windowed --name "$NAME" \
  --osx-bundle-identifier local.threebody.sim \
  --add-binary "$HERE/ffmpeg_$ARCH:." \
  --distpath "dist_$ARCH" --workpath "work_$ARCH" --specpath "work_$ARCH" "$SRC"

rm -rf "$HERE/../${NAME}_$ARCH.app"
mv "dist_$ARCH/$NAME.app" "$HERE/../${NAME}_$ARCH.app"
echo "できました: $(cd "$HERE/.." && pwd)/${NAME}_$ARCH.app"
# 動作確認: .app/Contents/MacOS/$NAME --no-open --port 8801 &  → curl http://127.0.0.1:8801/ が 200 なら OK
# (初回起動は matplotlib のフォントキャッシュ作成で数十秒かかる)
