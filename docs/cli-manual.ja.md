# IRAE CLI 利用者マニュアル

## 1. 概要

IRAE CLIは、IRAEの推論、モデル評価、統計解析、画像位置合わせを他のシステムから実行するための非対話インターフェースです。入力待ちや確認ダイアログは発生しません。必要な値はコマンドライン引数またはJSONリクエストで明示します。

運用コマンドの標準出力には、最終結果のJSONオブジェクトを1個だけ出力します。進捗は標準エラー出力へJSON Lines（1行1 JSON）形式で出力するため、結果とログを個別に扱えます。

## 2. 起動方法

単体EXE配布では、展開先の`irae-cli.exe`を実行します。

```powershell
.\irae-cli.exe infer --request infer.json > result.json 2> events.jsonl
```

ソース配布では`IRAE-CLI.bat`を使用できます。

```powershell
.\IRAE-CLI.bat infer --request infer.json
```

開発環境では次の方法でも起動できます。

```powershell
$env:PYTHONPATH = "src"
uv run python -m irae_cli infer --request infer.json
```

## 3. 共通入出力規約

### 3.1 JSONリクエスト

全コマンドで`--request <file>`を指定できます。`--request -`ではUTF-8 JSONを標準入力から読み取ります。推奨形式は次のエンベロープです。

```json
{
  "schema_version": "1.0",
  "command": "infer",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "checkpoint": "C:/work/models/best.zip",
    "output_dir": "C:/work/predictions",
    "image_format": "both",
    "device": "auto",
    "overwrite": false
  }
}
```

`parameters`の内容をJSONのルートへ直接記述する簡略形式も利用できます。コマンドライン引数とJSONの両方を指定した場合、コマンドライン引数が優先されます。パスは絶対パスを推奨します。

### 3.2 結果JSON

成功時の標準出力は次の形式です。

```json
{
  "schema_version": "1.0",
  "command": "infer",
  "status": "ok",
  "warnings": [],
  "result": {}
}
```

`--continue-on-error`を指定し、一部の画像またはグループだけが失敗した場合は`status`が`partial`となり、終了コード6を返します。失敗時は`status: "error"`となり、`error.code`で原因を機械判定できます。

### 3.3 進捗JSONL

標準エラー出力には`command_started`、`model_loaded`、`progress`、`image_failed`、`command_completed`などのイベントを出力します。各行は独立したJSONです。進捗が不要な場合は`--no-events`を指定します。

### 3.4 終了コード

| コード | 意味 |
|---:|---|
| 0 | 正常終了 |
| 2 | 引数またはリクエスト形式の誤り |
| 3 | 入力ファイル、入力ディレクトリ、出力先条件の誤り |
| 4 | Checkpoint、タスク、クラス定義の非互換 |
| 5 | 推論、解析、位置合わせなどの実行失敗 |
| 6 | `--continue-on-error`による部分成功 |
| 10 | 予期しない内部エラー |
| 130 | 利用者または上位プロセスによる中断 |

## 4. プロジェクト指定

`infer`、`evaluate`、`analyze`では`project`を指定します。次のいずれも利用できます。

- GUIが保存した`config/projects.json`。複数プロジェクトを含む場合は`project_name`も指定します。
- `ProjectProfile` 1件を記録した独立JSON。

プロジェクトJSON内の相対的な画像・ラベルパスは、そのJSONファイルの場所を基準に解決されます。クラス値、クラス色、無視クラス、解析既定値はプロジェクトから読み取ります。

## 5. 推論: `infer`

Checkpointを一度読み込み、選択画像を推論し、ラベルフォルダとは独立した出力先へPNGを保存します。

```powershell
.\irae-cli.exe infer `
  --project C:\work\config\projects.json `
  --project-name root-series-A `
  --checkpoint C:\work\models\best.zip `
  --output-dir C:\work\predictions `
  --image-format both
```

主なパラメータ:

- `project`, `project_name`: プロジェクト選択
- `checkpoint`: RootStats ZIP Checkpoint
- `output_dir`: 推論画像の出力ルート
- `image_format`: `color`、`class_id`、`both`
- `device`: `auto`、`cpu`、`cuda`、`cuda:0`など
- `images`: 対象を限定するファイル名またはstemの配列
- `overwrite`: 既存出力の上書き許可
- `continue_on_error`: 画像単位の失敗後も続行

出力画像は`output_dir/color`および`output_dir/class_id`へ保存されます。前処理、入力寸法、クラス値はCheckpointメタ情報から復元されます。前処理メタ情報がない場合は推測せず前処理なしで実行し、`warnings`とJSONLイベントへ警告を出します。

## 6. モデル評価: `evaluate`

手動ラベルが存在する画像だけを対象に、Accuracy、mean IoU、mean F1、クラス別Precision／Recall／F1／IoU、混同行列を計算します。

```json
{
  "command": "evaluate",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "checkpoint": "C:/work/models/best.zip",
    "csv": "C:/work/evaluation/metrics.csv",
    "prediction_output_dir": "C:/work/evaluation/predictions",
    "prediction_format": "both"
  }
}
```

`prediction_output_dir`を指定した場合、評価に使用した推論結果をそのまま保存します。画像保存のための再推論は行いません。`csv`はクラス別指標を保存するオプションです。

## 7. 統計・専門解析: `analyze`

推論と解析を一度に行う方法と、既に出力したclass-IDマスクを解析する方法があります。`checkpoint`と`mask_dir`は、どちらか一方だけを指定します。

汎用面積解析:

```powershell
.\irae-cli.exe analyze --request analyze-generic.json
```

```json
{
  "command": "analyze",
  "parameters": {
    "project": "C:/work/project.json",
    "checkpoint": "C:/work/models/best.zip",
    "profile": "generic",
    "csv": "C:/work/analysis/areas.csv",
    "prediction_output_dir": "C:/work/analysis/predictions"
  }
}
```

細根解析:

```json
{
  "command": "analyze",
  "parameters": {
    "project": "C:/work/project.json",
    "mask_dir": "C:/work/predictions/class_id",
    "profile": "fine_root",
    "root_class_values": [1, 2],
    "pixel_size_x_mm": 0.05,
    "pixel_size_y_mm": 0.05,
    "minimum_component_area_mm2": 0.1,
    "timestamp_pattern": "(\\d{8})",
    "timestamp_format": "%Y%m%d",
    "group_pattern": "^(tube_[0-9]+)",
    "trend_method": "moving_average",
    "trend_window": 3,
    "csv": "C:/work/analysis/fine-root.csv"
  }
}
```

`generic`は画像別・クラス別の画素数と面積比を出力します。`fine_root`は根長、投影面積、面積比、根長密度、連結成分数、移動平均トレンドを出力します。`valid_mask`には位置合わせで作成した共通有効領域PNGを指定できます。

## 8. 画像位置合わせ: `register`

時系列画像をグループ化・時刻順に並べ、各画像を位置合わせします。既定の`sequential`は直前の採用画像との類似性を優先し、変換を先頭座標系へ累積します。

```json
{
  "command": "register",
  "parameters": {
    "input_dir": "C:/work/timeseries",
    "output_dir": "C:/work/registered",
    "group_pattern": "^(tube_[0-9]+)",
    "timestamp_pattern": "(\\d{8})",
    "timestamp_format": "%Y%m%d",
    "settings": {
      "strategy": "sequential",
      "failure_policy": "exclude",
      "bidirectional_check": true,
      "max_level": 4,
      "gamma": 2.2,
      "min_ecc_score": 0.8,
      "max_translation_px": 50.0,
      "max_bidirectional_error_px": 3.0
    }
  }
}
```

グループごとの出力には、位置合わせ画像、フレーム別有効領域、共通有効領域、`quality.csv`、`registration.json`が含まれます。品質基準を満たさないフレームは`failure_policy: "exclude"`で除外され、`"stop"`ではグループ処理が失敗します。

## 9. 上位システムからの呼び出し

PowerShell例:

```powershell
$process = Start-Process -FilePath .\irae-cli.exe `
  -ArgumentList @("evaluate", "--request", "evaluate.json") `
  -RedirectStandardOutput result.json `
  -RedirectStandardError events.jsonl `
  -Wait -PassThru
if ($process.ExitCode -notin @(0, 6)) {
  throw "IRAE CLI failed: $($process.ExitCode)"
}
```

処理結果の判定には表示メッセージではなく、終了コード、`status`、`error.code`を使用してください。出力の上書きは既定で禁止されます。再実行時に既存ファイルを置換する場合だけ`overwrite: true`を明示してください。

## 10. バージョン互換性

現行プロトコルは`schema_version: "1.0"`です。上位システムは未知のJSONフィールドを無視し、利用する必須フィールドだけを検証してください。破壊的変更が必要になった場合はプロトコルのメジャーバージョンを更新します。

