# ラベル品質補正ツール

`clean_segmentation_labels.py` は、Semantic Segmentation 用の5色PNGラベルを補正します。

```powershell
python tools\clean_segmentation_labels.py `
  --input-dir "C:\data\labels" `
  --output-dir "C:\data\labels_cleaned"
```

処理内容は次の順です。

1. 各画素を、黒・赤・青・緑・白のうちRGBユークリッド距離が最も近い色へ割り当てます。JPEG変換や補間で少し色がずれた画素も正しいクラスへ戻せます。
2. 赤クラスが存在し、緑クラスが存在しない画像では、赤領域の8近傍輪郭を緑クラスへ置き換えます。緑が1画素でも存在する画像には適用しません。
3. 背景（黒）以外のクラスを一つの前景マスクにまとめ、8近傍の連結成分を調べます。異なるクラス色が接触している場合も一つの成分として扱います。
4. 面積が8画素以下の成分を背景へ置き換えます。
5. 入力と同名のPNGを出力先へ保存します。入力ファイルは変更しません。

色の順序を変更する場合は、先頭を必ず黒にして指定します。

```powershell
python tools\clean_segmentation_labels.py `
  --input-dir labels `
  --output-dir labels_cleaned `
  --colors "0,0,0;255,0,0;0,0,255;0,255,0;255,255,255"
```

小領域の基準を変更する場合は `--minimum-size N` を指定します。`N` 以下の面積が除去されます。

詳細は次で確認できます。

```powershell
python tools\clean_segmentation_labels.py --help
```
