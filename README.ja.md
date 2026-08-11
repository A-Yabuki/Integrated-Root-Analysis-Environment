# IRAE — Integrated Root Analysis Environment

[English](README.md)

IRAEは、semantic segmentation向けのアノテーション、モデル訓練、推論・評価、統計解析を1つの画面で扱うデスクトップアプリケーションです。汎用的なセグメンテーション作業を維持しながら、土壌断面画像を用いた細根動態研究向けの計測・時系列解析を統合しています。

> 現在は開発版です。解析結果を研究利用する前に、既知データを用いて処理条件と結果を検証してください。

## 主な機能

- 複数プロジェクトの作成、保存、切り替え、削除
- クラス定義画面とPNG形式のセグメンテーションラベル
- ブラシ、消去、領域選択、Undo/Redo、前画像からのコピー
- サムネイル／ファイル名表示の切り替え
- Checkpointメタ情報に基づくモデル構築と推論前処理
- モデル評価、混同行列、クラス別Precision／Recall／F1／IoU
- クラス別softmax確率のヒートマップ表示、float32 NPZ／16-bit PNG出力
- 生結果を保持した、強い種と局所適応閾値によるクラス別確率場補正
- 推論統計と推論画像の独立出力
- DeepLabV3+／標準U-Net／ViTの訓練、高度なハイパーパラメータ設定
- CLAHEを含む決定的前処理、CPU／複数GPU選択、損失・検証指標グラフ、学習経過CSV
- 新規学習、実行状態を含む完全再開、重みだけを使う追加学習の明確な選択
- モデル構造の画面表示、ONNX／TensorBoard形式の出力
- 汎用面積統計と、根長・投影面積・根長密度・トレンド抽出
- 時系列画像の逐次／固定基準位置合わせと共通有効領域解析
- クロップ、独立した画像位置合わせ、ユーザースクリプトプラグイン
- 日本語／英語UIとRootStatsロギング
- 他システム連携向けの非対話CLI（訓練・推論・評価・解析・位置合わせ、JSON結果、JSONL進捗、安定終了コード）

## 動作環境

- Windows 10／11（64 bit）
- Python 3.14
- [uv](https://docs.astral.sh/uv/) 0.11以降
- CPU、またはCUDA対応NVIDIA GPU
- 十分な空き容量（PyTorch、CUDAランタイム、学習モデルを含むため数GB以上を推奨）

## クイックスタート

### 単体EXE配布ZIPから（推奨）

1. ZIPを、書き込み可能な任意のフォルダへ展開します。
2. `IRAE.exe`を実行します。

Python、uv、PyTorchを別途インストールする必要はありません。初回起動時はPyInstallerの一時展開に時間がかかる場合があります。
GUIモジュールは起動用ワーカーで読み込み、その間もアニメーション付きスプラッシュを動かし続けます。全タブの初期化完了後にメイン画面を表示するため、タブを開いた時点で起動処理が遅延実行されることはありません。`resources/kidney-bean-plant-timelapse.gif`の中央を切り出して表示するため、起動処理を変更せず画像を差し替えられます。

### ソース配布ZIPから

1. ZIPを、書き込み可能な任意のフォルダへ展開します。
2. Python 3.14とuvをインストールします。
3. `install.bat`を実行します。
4. セットアップ完了後、`IRAE.bat`を実行します。

### 開発リポジトリから

```powershell
uv sync
.\run.bat
```

Pythonから直接起動する場合:

```powershell
$env:PYTHONPATH = "src"
uv run python -m annotator
```

## 基本的な利用手順

1. 「プロジェクト」タブでプロジェクト名、画像フォルダ、ラベルフォルダ、クラス、解析設定を登録します。
2. 「アノテーション」タブで教師ラベルを作成します。
3. 「訓練」タブでDeepLabV3+、U-Net、ViTのいずれかと、前処理、実行条件を選び、モデルを訓練します。
4. 「モデル活用」タブでCheckpointを読み込み、まずモデル評価を実行します。
5. 精度を確認後、推論画像出力、推論統計、または「解析」タブで研究用解析を行います。

詳しいGUI操作は[日本語GUI利用者マニュアル](docs/user-manual.ja.md)または[English GUI User Manual](docs/user-manual.md)を参照してください。補正アルゴリズムと限界は[確率場補正の技術解説](docs/probability-field-refinement.ja.md)に記載し、[英語主版](docs/probability-field-refinement.md)も用意しています。CLI連携は[日本語CLIマニュアル](docs/cli-manual.ja.md)または[English CLI Manual](docs/cli-manual.en.md)を参照してください。任意スクリプトの仕様は[アノテーションスクリプトプラグイン](docs/annotation-script-plugins.md)に記載しています。

## データと出力

- 入力画像: PNG、JPEG、TIFF、BMP
- ラベル: 入力画像と同名のPNG。クラス定義色で保存されます。
- モデルCheckpoint: RootStatsのメタ情報とモデルパラメータを含むZIP
- 完全再開状態: 完了epochごとに原子的に更新される`resume_latest.zip`
- ログ: `logs/annotator.log`
- プロジェクト設定: `config/projects.json`
- 訓練結果: `models/<実行日時>/`
- 既定の推論画像出力: `predictions/`
- 既定のクラス確率出力: `probabilities/`

画像・ラベル・出力先には、アプリケーションから書き込めるフォルダを指定してください。元画像とラベルは別フォルダに分けることを推奨します。

## 推論入力の再現性

Checkpointには、訓練時のモデル構造、クラス、入力寸法、前処理、チャンネル平均・標準偏差が保存されます。モデル評価、アノテーション支援、推論統計、専門解析では同じ入力パイプラインが使用されます。

前処理メタ情報が存在しないCheckpointでは設定を推測せず、前処理なしで推論し、画面とログに警告を出します。

## テスト

```powershell
uv run pytest -q
uv run ruff check src tests tools
```

画像位置合わせは画像内容やOpenCVの実装差によって品質判定が変わる場合があります。配布前には対象データに近い画像でプレビューと品質指標を確認してください。

## 配布モジュールの作成

コードまたは文書を更新した後、次を実行します。

```powershell
uv sync
uv pip install --python .venv\Scripts\python.exe -r packaging\requirements-build.txt
uv run python tools/build_distribution.py --mode all
```

次の4つが`dist/`へ生成されます。

- `IRAE-<version>-windows-x64/`: 単体EXEを含む展開済み配布フォルダ
- `IRAE-<version>-windows-x64.zip`: 一般利用者向け単体EXE配布ZIP
- `IRAE-<version>-windows-source/`: 展開済み配布フォルダ
- `IRAE-<version>-windows-source.zip`: 配布用ZIP

`--mode executable`または`--mode source`で片方だけを生成できます。EXE版にはGUI用`IRAE.exe`と自動連携用`irae-cli.exe`が含まれ、Pythonと依存ライブラリは内包されます。ソース版には`IRAE-CLI.bat`を含む起動・セットアップバッチ、設定例、固定依存関係が含まれます。両方に英日README、英日GUI利用者マニュアル、英日CLIマニュアル、チェックサム一覧を同梱します。バージョンは`pyproject.toml`の`project.version`から取得します。

EXE生成後は、ビルダーがGUIを開かずに自己診断を実行し、PySide6、PyTorch、OpenCV、モデル・解析モジュールなどを読み込めることを確認します。結果はEXE版の`RUNTIME_CHECK.json`へ同梱されます。

単体EXEはコード署名を行っていません。配布先のWindows Defenderや組織ポリシーによって警告される場合があります。正式配布ではコード署名証明書による署名を推奨します。

## ライセンス

[LICENSE](LICENSE)を参照してください。
