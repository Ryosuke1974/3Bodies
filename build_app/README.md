# 3体問題シミュレータ .app のビルド記録

`../simgui.py`(標準 http.server + matplotlib + pywebview)を PyInstaller で `.app` にしたもの。

## 再ビルド(Intel でも Apple Silicon でも)
```
cd Chaos/build_app
./build.sh          # → Chaos/3体問題シミュレータ_<arch>.app
```
**Apple Silicon 版を作るには、arm64 の Mac で arm64 ネイティブの Python 3 を使う。**
Intel の Python(`/usr/local/bin/python3` など)では x86_64 版しかできない
(今回の環境は Intel の Python 3.15 だったので、作ったのは x86_64 版のみ)。
build.sh はアーキ別に venv と ffmpeg を用意するので、両方の版を並べて置ける。

## 設計上の要点(次に作るとき忘れないこと)
- **ffmpeg は imageio-ffmpeg の静的ビルドを同梱する。** Homebrew の ffmpeg は
  `/usr/local/Cellar/...` の dylib に依存し、他の Mac で動かない。
- `.app` ではカレントディレクトリが `/` なので、`simgui.py` は `sys.frozen` のとき
  動画を `~/Movies` に保存し、`rcParams["animation.ffmpeg_path"]` を同梱 ffmpeg に向ける。
- ポートは自動選択(`--port 0`)。`--browser` で従来のブラウザ表示、`--no-open` でウィンドウなし(テスト用)。
- `/render` は frame_frac 以外が同じなら図(`build`)を使い回す(`_figcache`)。再生は 1 コマ約 0.15 秒。
- 署名なし。他の Mac では右クリック→「開く」。署名・公証が要るなら別途 Developer ID が必要。
- 初回起動は matplotlib のフォントキャッシュ作成で遅い。

## 動作確認
```
"3体問題シミュレータ_<arch>.app/Contents/MacOS/3体問題シミュレータ" --no-open --port 8801 &
curl -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8801/     # 200
curl -o /dev/null -w "%{http_code}\n" "http://127.0.0.1:8801/render?frame_frac=0.1"
```
