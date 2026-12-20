"""Minimal Japanese/English translation support for the annotation UI."""

from __future__ import annotations

Language = str

_language: Language = "ja"

_MESSAGES: dict[Language, dict[str, str]] = {
    "ja": {
        "window_title": "細根画像分析統合環境",
        "language": "言語",
        "language_japanese": "日本語",
        "language_english": "English",
        "scripts": "スクリプト",
        "crop": "クロップ",
        "crop_tool_title": "画像クロップ",
        "crop_source": "入力フォルダ",
        "crop_destination": "出力フォルダ",
        "crop_size": "クロップサイズ",
        "crop_padding": "パディングを使用",
        "crop_padding_tooltip": (
            "有効時は画像端を反射パディングします。無効時は出力サイズを維持するため、端部のクロップを重複させます。"
        ),
        "run": "実行",
        "select_directory": "フォルダを選択",
        "crop_invalid_source": "有効な入力フォルダを指定してください。",
        "crop_invalid_destination": "出力フォルダを指定してください。",
        "crop_invalid_size": "クロップサイズには1以上の整数を指定してください。",
        "crop_failed": "クロップ処理に失敗しました: {error}",
        "crop_finished": "クロップ処理が完了しました。{count} 個の画像を出力しました。",
        "workspace_project": "プロジェクト",
        "workspace_annotation": "アノテーション",
        "workspace_training": "モデル訓練",
        "workspace_inference": "モデル活用",
        "workspace_analysis": "解析",
        "analysis_profile": "解析テンプレート",
        "analysis_profile_fine_root": "細根動態解析（推奨）",
        "analysis_profile_generic": "汎用セマンティックセグメンテーション",
        "analysis_settings": "解析設定…",
        "root_classes": "根として扱うクラス",
        "pixel_size_x_mm": "横方向の画素寸法 (mm/pixel)",
        "pixel_size_y_mm": "縦方向の画素寸法 (mm/pixel)",
        "calibration_status": "画素寸法の校正状態",
        "calibration_unset": "未校正（pxを使用）",
        "calibration_manual": "手動校正済み",
        "calibration_metadata": "画像メタデータから校正済み",
        "tooltip_calibration_status": (
            "校正済みの場合だけ半径と面積にmm・mm²を使用します。未校正では入力値が1.0でもpx単位へフォールバックします。"
        ),
        "minimum_component_area_mm2": "最小連結領域面積 (mm²)",
        "timestamp_pattern": "日時抽出用の正規表現",
        "timestamp_format": "日時形式",
        "group_pattern": "系列グループ抽出用の正規表現",
        "trend_method": "トレンド抽出",
        "trend_window": "トレンド窓幅",
        "trend_moving_average": "移動平均",
        "trend_none": "使用しない",
        "tooltip_root_classes": "複数選択したクラスを一つの根領域として解析します。",
        "tooltip_pixel_size": "画像上の1画素が表す実寸をミリメートル単位で指定します。",
        "calculate_pixel_size_from_dpi": "画像メタデータから画素寸法を計算",
        "tooltip_calculate_pixel_size_from_dpi": (
            "現在の対象画像のDPI、またはXResolution・YResolution・ResolutionUnitから横・縦方向の画素寸法を計算します。"
        ),
        "no_image_for_dpi": "解像度を読み取る対象画像がありません。先に画像フォルダを指定してください。",
        "dpi_not_available": "{name} に利用可能なDPIまたは単位付き解像度メタデータがありません。",
        "dpi_calibration_applied": (
            "{name} のDPI (X={dpi_x}, Y={dpi_y}) から画素寸法を計算しました。\n"
            "X={pixel_x} mm/pixel, Y={pixel_y} mm/pixel\n"
            "DPIは印刷用の値の場合があるため、実寸スケールと一致するか確認してください。"
        ),
        "tooltip_minimum_component_area": "この投影面積より小さい連結領域をノイズとして除外します。0で無効です。",
        "tooltip_timestamp_pattern": (
            "ファイル名から日時文字列を取り出す正規表現です。最初のキャプチャグループを使用します。空欄なら日時を使用しません。"
        ),
        "tooltip_timestamp_format": "抽出した日時文字列を解釈するPython strptime形式です。例: %Y%m%d",
        "tooltip_group_pattern": ("チューブや観察位置などをファイル名から取り出す正規表現です。最初のキャプチャグループを系列名として使用します。"),
        "tooltip_trend_method": "生の計測値から表示用トレンドを抽出する方法です。CSVには生値も常に出力されます。",
        "tooltip_trend_window": "移動平均に使用する観測数です。偶数の場合は次の奇数として計算します。",
        "root_class_required": "細根解析では、根として扱うクラスを少なくとも1つ選択してください。",
        "probability_refinement_settings": "確率場補正設定…",
        "probability_refinement": "確率場補正",
        "refinement_summary_disabled": "無効（生のargmaxを使用）",
        "refinement_summary_enabled": "{count}クラスで有効",
        "prediction_result_mode": "使用する推論マスク",
        "raw_prediction": "生のargmax",
        "refined_prediction": "確率場補正（有効クラスのみ）",
        "probability_display": "表示内容",
        "probability_display_probability": "softmax確率ヒートマップ",
        "probability_display_raw": "生argmaxの選択クラス領域",
        "probability_display_refined": "補正後の選択クラス領域",
        "probability_display_added": "補正で追加された領域",
        "probability_display_removed": "補正で除外された領域",
        "probability_display_seeds": "強い種",
        "refinement_diagnostics_summary": (
            "補正 v{version}: 種 {seeds}px / 成長 {grown}px / 追加 {added}px / 除外 {removed}px / 除外成分 {components}"
        ),
        "refinement_not_enabled_for_class": "このクラスの確率場補正は無効です。",
        "probability_refinement_description": (
            "高確率の種から局所的に目立つ弱確率領域だけを成長させます。生のsoftmax確率とargmaxマスクは変更されません。"
        ),
        "refinement_class": "対象クラス",
        "refinement_method": "補正方式",
        "refinement_method_legacy": "従来方式（局所閾値と強い種）",
        "refinement_method_adaptive": "適応傾斜方式（弱い種と成長予算）",
        "refinement_adaptation_strength": "場の強弱への適応度",
        "refinement_gradient_limit": "下降傾斜の上限（確率差／局所半径）",
        "refinement_growth_budget": "基本成長予算（局所半径単位）",
        "refinement_weak_seed_enabled": "支持された弱い種からも回収する",
        "refinement_weak_competition_tolerance": "弱い場のクラス競合許容差",
        "refinement_weak_seed_threshold": "弱い種の確率閾値",
        "refinement_weak_seed_prominence": "弱い種の局所突出差",
        "refinement_weak_seed_minimum_pixels": "弱い核の最小面積 (px)",
        "refinement_weak_seed_minimum_area_mm2": "弱い核の最小面積 (mm²、0でpxを使用)",
        "refinement_shape_constraint": "弱い種に細長い形状を要求する",
        "refinement_minimum_elongation": "形状指標 L²/A の下限",
        "refinement_shape_unavailable": "形状条件は細根動態解析で適用します。一般解析では設定を保持したまま無効になります。",
        "refinement_advanced": "新方式の詳細設定を表示",
        "tooltip_refinement_method": "従来方式を保持したまま、クラスごとに新方式へ切り替えられます。",
        "tooltip_refinement_adaptation_strength": "強い場で閾値を厳しく、弱い場で緩くします。0でも傾斜制限と成長予算は適用されます。",
        "tooltip_refinement_gradient_limit": "移動方向にこの値より急に確率が下がる境界を越えません。高いほど境界を越えやすくなります。",
        "tooltip_refinement_growth_budget": "種から累積できる移動コストの基準値です。弱い場では増え、強い場では減ります。",
        "tooltip_refinement_weak_seed_enabled": "周囲との差と核面積で支持された弱い領域を、強い種がなくても回収します。",
        "tooltip_refinement_weak_competition_tolerance": "弱い場で許容する他クラスへの負け幅です。通常の競合許容差以上に設定します。",
        "tooltip_refinement_weak_seed_threshold": "弱い種に要求する生確率です。絶対下限以上、強い種閾値以下に設定します。",
        "tooltip_refinement_weak_seed_prominence": "軽く平滑化した確率が局所平均を上回る最小差です。一様な曖昧領域を種にしません。",
        "tooltip_refinement_weak_seed_minimum_pixels": "成長前の弱い核に要求する元画像換算面積です。モデル出力上でも最低2画素を要求します。",
        "tooltip_refinement_weak_seed_minimum_area_mm2": "校正済みの場合に弱い核へ適用する物理面積です。0ならpx指定を使用します。",
        "tooltip_refinement_shape_constraint": "細根動態解析で弱い核の細長さを確認します。強い種と最終マスク全体には適用しません。",
        "tooltip_refinement_minimum_elongation": "骨格長Lと面積AからL²/Aを求めます。高いほど弱い核に細長い形状を要求します。",
        "probability_display_weak_seeds": "弱い種",
        "probability_display_strength": "場の強さ（指標）",
        "probability_display_gradient": "下降傾斜（8近傍最大）",
        "probability_display_threshold": "実効成長閾値",
        "probability_legend_strength": "場の強さ 0–1（正解確率ではありません）",
        "probability_legend_gradient": "確率差／局所半径（上限を超える値は同色、カーソルで実値を表示）",
        "probability_legend_threshold": "成長判定に使う確率閾値 0–1",
        "probability_diagnostic_cursor": "{name}: {value}",
        "refinement_adaptive_summary": "方式: {method} / 弱い種 {weak}px",
        "refinement_protected_class": "（補正対象外）",
        "refinement_enabled": "このクラスの補正を有効にする",
        "refinement_high_threshold": "強い種の閾値",
        "refinement_grow_threshold": "成長閾値の上限",
        "refinement_absolute_floor": "絶対下限",
        "refinement_local_k": "局所標準偏差係数 k",
        "refinement_competition_tolerance": "クラス競合許容差",
        "refinement_local_radius_px": "局所半径 (px)",
        "refinement_local_radius_mm": "局所半径 (mm、0でpxを使用)",
        "refinement_minimum_pixels": "最小連結面積 (px)",
        "refinement_minimum_area_mm2": "最小連結面積 (mm²、0でpxを使用)",
        "refinement_physical_enabled": "校正済みの画素寸法があるため、設定したmm・mm²値を優先します。",
        "refinement_physical_disabled": "画素寸法が未校正のため、半径と面積にはpx値を使用します。",
        "tooltip_refinement_enabled": "クラスごとに明示的に有効化した場合だけ派生補正マスクへ適用します。",
        "tooltip_refinement_high_threshold": "この確率以上で、かつ他クラス以上の画素を成長開始点にします。",
        "tooltip_refinement_grow_threshold": "局所適応閾値の上限です。下げるほど弱い延長部を取り込みやすくなります。",
        "tooltip_refinement_absolute_floor": "局所的に目立っていても、この確率未満の画素は取り込みません。",
        "tooltip_refinement_local_k": "局所平均に加える標準偏差の倍率です。上げるほど局所的に明瞭な領域だけを残します。",
        "tooltip_refinement_competition_tolerance": "他クラスに僅かに負ける境界を候補として許容する差です。上げすぎると漏れが増えます。",
        "tooltip_refinement_local_radius_px": "未校正時、またはmm値が0の場合に局所平均・標準偏差へ使う元画像上の半径です。",
        "tooltip_refinement_local_radius_mm": "校正済み画像で使う物理半径です。0ならpx指定へフォールバックします。",
        "tooltip_refinement_minimum_pixels": "この元画像換算面積未満の連結成分を除外します。0で無効です。",
        "tooltip_refinement_minimum_area_mm2": "校正済み画像で使う最小物理面積です。0ならpx指定へフォールバックします。",
        "analysis_source": "解析対象",
        "analysis_source_manual": "マニュアルラベル",
        "analysis_source_prediction": "モデル推論結果",
        "analysis_workspace_description": "入力元と解析テンプレートを選択します。細根解析では校正値に基づく根長、投影面積、トレンドを計算します。",
        "time_series_registration": "時系列画像の位置合わせ",
        "image_registration_tool": "画像位置合わせ…",
        "registration_tool_title": "画像位置合わせ",
        "registration_input_settings": "入力と系列設定",
        "registration_source_directory": "入力画像フォルダ",
        "include_subdirectories": "サブフォルダ内の画像も含める",
        "registration_output_directory": "結果の保存先",
        "registration_quality_settings": "位置合わせと品質設定",
        "registration_invalid_source": "有効な入力画像フォルダを指定してください。",
        "registration_no_images": "入力フォルダに対応画像がありません。",
        "registration_output_required": "位置合わせ結果の保存先を指定してください。",
        "enable_registration": "解析前に画像を位置合わせする",
        "registration_strategy": "基準画像",
        "registration_strategy_sequential": "直前の正常画像（推奨）",
        "registration_strategy_fixed": "先頭画像に固定",
        "use_common_valid_region": "全時点の共通有効領域だけを解析する（推奨）",
        "bidirectional_quality_check": "前後方向の整合性を確認する",
        "registration_failure_policy": "品質不良時",
        "registration_failure_exclude": "対象画像を除外して継続",
        "registration_failure_stop": "位置合わせを停止",
        "show_advanced_quality_settings": "高度な品質設定を表示",
        "minimum_ecc_score": "最小ECC値",
        "maximum_translation_px": "最大移動量 (px)",
        "maximum_round_trip_error_px": "最大往復誤差 (px)",
        "prepare_registration": "位置合わせを実行・確認",
        "registration_preview": "位置合わせ結果をプレビュー",
        "export_registration_results": "位置合わせ結果を保存…",
        "select_registration_output_directory": "位置合わせ結果の保存先を選択",
        "registration_output_overwrite_confirmation": ("保存先に既存の位置合わせ結果があります。既存の画像、マスク、品質情報を上書きしますか？"),
        "registration_export_complete": "{series}系列、{files}ファイルの位置合わせ結果を保存しました: {path}",
        "registration_export_error": "位置合わせ結果の保存エラー",
        "registration_reference": "参照画像",
        "ecc_score": "ECC値",
        "translation_px": "移動量 X, Y (px)",
        "rotation_degrees": "回転 (度)",
        "scale": "スケール X, Y",
        "round_trip_error_px": "往復誤差 (px)",
        "registration_status_reference": "基準",
        "registration_status_included": "解析対象",
        "registration_status_excluded": "品質不良のため除外",
        "registration_status_error": "位置合わせエラー",
        "registration_summary": "系列: {series}　解析対象: {included}　除外: {excluded}　最小共通領域: {common}%",
        "registration_reference_view": "系列の先頭画像",
        "registration_aligned_view": "位置合わせ後",
        "registration_overlay_view": "重ね合わせ（赤色部分は共通領域外）",
        "registration_progress": "時系列画像を位置合わせしています…",
        "registration_progress_detail": "{group}: {name} を処理しています",
        "registration_cancelled": "画像の位置合わせをキャンセルしました。",
        "registration_error": "画像位置合わせエラー",
        "registration_no_valid_frames": "位置合わせの品質条件を満たす画像がありません。",
        "registration_common_region_empty": "系列「{group}」には、全時点で共通する有効領域がありません。",
        "cancel": "キャンセル",
        "tooltip_registration_strategy": (
            "通常は、経時変化後の画像との類似性を保つため直前の正常画像を使用します。変換行列だけを累積し、各元画像は最終座標へ1回だけ変換されます。"
        ),
        "tooltip_common_valid_region": "位置合わせ後の全画像に実画素が存在する領域の論理積だけを、面積や比率の分母を含めて解析します。",
        "tooltip_bidirectional_quality_check": "前画像→現画像と現画像→前画像の変換を合成し、元の座標へ戻る誤差を品質判定に使用します。",
        "tooltip_registration_failure_policy": "ECC値、移動量または往復誤差が条件を外れた画像を除外するか、処理全体を停止します。",
        "tooltip_minimum_ecc_score": "隣接画像間の類似度の下限です。1に近いほど類似しています。推奨初期値は0.8です。",
        "tooltip_maximum_translation_px": "隣接画像間で許容する平行移動量です。画像取得条件に合わせて調整してください。",
        "tooltip_maximum_round_trip_error_px": "前後方向の変換後に画像四隅が元の位置からずれてよい最大距離です。",
        "image": "画像",
        "series_group": "系列",
        "capture_time": "撮影日時",
        "root_length_mm": "根長 (mm)",
        "projected_area_mm2": "投影面積 (mm²)",
        "root_length_density": "根長/観察面積 (mm/cm²)",
        "trend_root_length_mm": "根長トレンド (mm)",
        "observation_index": "観測順",
        "measurement": "計測値",
        "fine_root_trend": "細根トレンド",
        "fine_root_analysis_summary": "{images}画像　平均根長: {length} mm　平均投影面積: {area} mm²　平均面積率: {ratio}%",
        "generic_analysis_summary": "{images}画像 / {pixels}画素を解析しました",
        "export_analysis_csv": "解析結果CSVの保存先を選択",
        "model_use_setup": "共通モデル設定",
        "model_use_description": (
            "目的を選択してください。モデル評価、クラス確率、推論統計解析では教師ラベルを変更しません。"
            "アノテーション支援で結果を保存する場合だけ、確認後にラベルへ反映します。"
        ),
        "model_evaluation": "モデル評価",
        "model_statistics": "推論統計解析",
        "class_probability": "クラス確率",
        "open_class_probability": "クラス確率を開く",
        "probability_description": "画像とクラスを選び、そのクラスに対する画素ごとの推論確率を0～100%の固定スケールで確認します。",
        "probability_calibration_warning": (
            "表示値はモデル出力をsoftmax変換した未校正の確率です。実際の正解確率や、校正済みの信頼度を保証するものではありません。"
        ),
        "probability_image": "対象画像",
        "probability_class": "対象クラス",
        "probability_overlay_source": "原画像へヒートマップを重ねる",
        "probability_heatmap_opacity": "ヒートマップ不透明度",
        "show_probability": "クラス確率を表示",
        "probability_summary": "最小: {minimum}%　平均: {mean}%　最大: {maximum}%",
        "probability_cursor": "座標: ({x}, {y})　確率: {probability}%　予測クラス: {predicted}",
        "probability_cursor_none": "画像上にカーソルを移動すると、画素ごとの確率を表示します。",
        "probability_ready": "{name} のクラス確率を表示しました",
        "probability_error": "クラス確率表示エラー",
        "probability_export_classes": "出力クラス",
        "probability_selected_class": "表示中のクラス",
        "probability_all_classes": "全クラス",
        "probability_export_format": "確率出力形式",
        "probability_format_npz": "圧縮NPZ（float32）",
        "probability_format_png16": "16-bit PNG",
        "probability_format_both": "圧縮NPZと16-bit PNG",
        "probability_output_directory": "確率出力フォルダ",
        "select_probability_output_directory": "クラス確率の出力フォルダを選択",
        "overwrite_existing_probabilities": "既存の確率出力を上書きする",
        "probability_export_size_warning": "全画像・全クラスを元画像寸法で保存すると、出力サイズが非常に大きくなる場合があります。",
        "export_probability_data": "クラス確率を保存",
        "probability_output_directory_required": "クラス確率の出力フォルダを指定してください。",
        "probability_export_complete": (
            "{count}画像、{files}ファイルを保存しました（既存の推論結果を再利用: {reused}、追加推論: {inferred}）: {path}"
        ),
        "probability_export_error": "クラス確率の保存エラー",
        "probability_output_exists": "既存の確率出力があります。上書きを有効にするか、別のフォルダを指定してください。\n{path}",
        "prediction_image_export": "推論結果出力",
        "prediction_export_description": (
            "モデル推論結果をアノテーション用ラベルへ反映せず、任意のフォルダへPNG画像として保存します。"
            "直前のモデル評価・推論統計解析で得た結果は再推論せずに利用します。"
            "出力は形式別のcolor、class_idサブフォルダに保存されます。"
        ),
        "open_prediction_export": "推論結果画像を保存…",
        "last_model_result": "直前の評価・統計解析結果（再推論なし）",
        "prediction_cache_ready": "直前の処理で得た{count}画像の推論結果を、そのまま保存できます。",
        "no_cached_prediction_result": "保存できる直前の評価・統計解析結果がありません。",
        "prediction_output_directory": "出力フォルダ",
        "select_prediction_output_directory": "推論結果の出力フォルダを選択",
        "prediction_image_format": "出力画像形式",
        "prediction_format_color": "カラー画像（推奨）",
        "prediction_format_class_id": "クラスID画像",
        "prediction_format_both": "カラー画像とクラスID画像",
        "overwrite_existing_predictions": "既存の推論結果を上書きする",
        "export_prediction_images": "推論して画像を保存",
        "prediction_output_directory_required": "推論結果の出力フォルダを指定してください。",
        "prediction_export_complete": (
            "{count}画像、{files}ファイルを保存しました（既存の推論結果を再利用: {reused}、追加推論: {inferred}）: {path}"
        ),
        "prediction_export_complete_short": "{count}画像の推論結果を保存しました",
        "prediction_export_error": "推論結果の保存エラー",
        "prediction_output_exists": "既存の出力ファイルがあります。上書きを有効にするか、別のフォルダを指定してください。\n{path}",
        "annotation_assistance": "アノテーション支援",
        "evaluation_description": "ラベル済み画像を教師データとして推論結果と比較します。モデル採用前の精度確認にはこの画面を使用してください。",
        "run_evaluation": "ラベル済み画像で評価を実行",
        "evaluation_requires_labels": "モデル評価には、マニュアルで作成したラベルが1枚以上必要です。",
        "evaluation_complete": "{count} 枚の画像でモデル評価が完了しました",
        "evaluation_error": "モデル評価エラー",
        "evaluation_summary": "対象: {images} 枚 / {pixels} 画素　Accuracy: {accuracy}%　mIoU: {miou}%　平均F1: {f1}%",
        "evaluation_comparison_summary": (
            "対象: {images}枚 / {pixels}画素（調整用から除外: {excluded}枚）\n"
            "生結果 — Accuracy {raw_accuracy}% / mIoU {raw_miou}% / Macro F1 {raw_f1}%\n"
            "補正結果 — Accuracy {refined_accuracy}% / mIoU {refined_miou}% / Macro F1 {refined_f1}%"
        ),
        "evaluation_only_tuning_images": "ラベル済み画像がすべて補正パラメータの調整用に指定されています。最終評価用画像を分けてください。",
        "suggest_refinement_settings": "調整用画像から補正設定を提案…",
        "refinement_tuning_images": "補正パラメータの調整用画像",
        "refinement_tuning_description": (
            "補正値の探索だけに使うラベル済み画像を選択します。選択した画像は最終モデル評価から除外されます。"
        ),
        "refinement_tuning_required": "少なくとも1枚を選択してください。",
        "refinement_tuning_split_required": (
            "調整用と最終評価用を分離するため、ラベル済み画像が2枚以上あり、"
            "少なくとも1枚を評価用に残す必要があります。"
        ),
        "refinement_tuning_progress": "調整用画像の確率とラベルを準備しています…",
        "refinement_parameter_search": "クラス別補正パラメータを決定的に探索しています…",
        "refinement_tuning_error": "補正設定の提案エラー",
        "refinement_suggestion_title": "確率場補正の提案",
        "refinement_suggestion_intro": "調整用画像 {count}枚での結果:",
        "refinement_suggestion_class": (
            "{name}: 生IoU {raw}% → 補正IoU {refined}% / Precision {precision}% / 偽陽性成分 {components} / {action}"
        ),
        "refinement_suggestion_enable": "補正を提案",
        "refinement_suggestion_disable": "改善なしのため補正なしを提案",
        "refinement_suggestion_apply_question": "この提案をプロジェクト設定へ反映しますか？保存するにはプロジェクトの「保存」を押してください。",
        "refinement_suggestion_applied": "提案を現在のプロジェクトフォームへ反映しました。最終評価では調整用画像を除外します。",
        "manual_pixels": "教師画素数",
        "predicted_pixels": "推論画素数",
        "precision": "適合率 (%)",
        "recall": "再現率 (%)",
        "f1_score": "F1 (%)",
        "mean_iou_class": "IoU (%)",
        "confusion_matrix": "混同行列（行: 教師クラス、列: 推論クラス）",
        "raw_metric": "生: {metric}",
        "refined_metric": "補正: {metric}",
        "raw_confusion_matrix": "生結果の混同行列（行: 教師クラス、列: 推論クラス）",
        "refined_confusion_matrix": "補正結果の混同行列（行: 教師クラス、列: 推論クラス）",
        "model_statistics_description": (
            "推論マスクから画像別・クラス別の画素数と面積比を計算します。ラベルは作成・変更されません。研究・統計解析用の明細はCSVへ出力できます。"
        ),
        "run_model_statistics": "推論して統計を計算",
        "model_statistics_complete": "{count} 枚の推論統計を計算しました",
        "model_statistics_error": "推論統計解析エラー",
        "model_statistics_summary": "解析対象: {images} 枚 / {pixels} 画素",
        "annotation_assistance_description": (
            "推論結果をアノテーションの下書きとして確認します。「プレビューをラベルへ反映」を実行した場合だけラベルファイルが更新されます。"
        ),
        "annotation_assistance_setup": "アノテーション支援の対象",
        "export_csv": "CSVを出力…",
        "export_evaluation_csv": "モデル評価CSVの保存先を選択",
        "export_model_statistics_csv": "推論統計CSVの保存先を選択",
        "csv_files": "CSVファイル (*.csv)",
        "csv_exported": "CSVを出力しました: {path}",
        "csv_export_error": "CSV出力エラー",
        "manual_statistics_setup": "マニュアル教師データの統計",
        "manual_statistics_description": (
            "マニュアルで作成・修正したラベルだけを集計します。モデル推論結果の統計は「モデル活用」→「推論統計解析」を使用してください。"
        ),
        "project_overview": "プロジェクト概要",
        "saved_projects": "保存済みプロジェクト",
        "project_name": "プロジェクト名",
        "new_project": "新規プロジェクト",
        "load_project": "選択したプロジェクトを開く",
        "delete_project": "選択したプロジェクトを削除",
        "delete_project_confirmation": (
            "プロジェクト「{name}」の登録設定を削除しますか？\n画像、ラベル、モデルなど、登録先フォルダ内のデータは削除されません。"
        ),
        "project_deleted": "プロジェクト設定を削除しました: {name}",
        "project_delete_error": "プロジェクト削除エラー",
        "deleted_project_still_open": "登録設定は削除されました。現在開いている画像とラベルは引き続き使用できます。",
        "save_project": "プロジェクトを保存",
        "edit_classes": "クラスを編集…",
        "class_summary": "クラス定義",
        "no_saved_projects": "保存済みプロジェクトはありません",
        "project_saved": "プロジェクトを保存しました: {name}",
        "project_save_error": "プロジェクト保存エラー",
        "project_settings_error": "プロジェクト設定エラー",
        "project_loaded": "プロジェクトを開きました: {name}",
        "add_class": "クラスを追加",
        "remove_class": "選択したクラスを削除",
        "select_color": "クラス色を選択",
        "class_id": "ID",
        "class_value": "値",
        "class_weight": "重み",
        "ignore_class": "無視",
        "class_color": "色",
        "image_folder": "画像フォルダ",
        "label_folder": "ラベルフォルダ",
        "class_count": "クラス数",
        "model_count": "学習済みモデル",
        "open_or_change_project": "プロジェクトを開く／変更",
        "training_setup": "訓練設定",
        "training_model": "モデル",
        "model_details": "モデル構造",
        "open_model_details": "高度な設定…",
        "training_details": "高度な訓練設定",
        "training_resource_estimate": "計算資源を試算",
        "resource_ui_available": (
            "試算上は容量内"
        ),
        "resource_ui_tight": (
            "余裕が少ない"
        ),
        "resource_ui_insufficient": (
            "容量不足の見込み"
        ),
        "resource_ui_unknown": (
            "空き容量を確認できない"
        ),
        "resource_ui_ram": (
            "RAM（メインメモリ）"
        ),
        "resource_ui_gpu": (
            "GPU メモリ（{device}）"
        ),
        "resource_ui_required": (
            "推定必要量（追加分）"
        ),
        "resource_ui_free": (
            "現在の空き容量"
        ),
        "resource_ui_shortfall": (
            "不足量"
        ),
        "resource_ui_remaining": (
            "試算後の余裕"
        ),
        "resource_ui_ratio": (
            "現在の空き容量に対する推定必要量：{percent}%"
        ),
        "resource_ui_no_reading": (
            "空き容量を取得できないため、割合は表示できません。"
        ),
        "resource_ui_zero_free": (
            "空き容量がゼロのため、割合は計算できません。"
        ),
        "resource_ui_settings": (
            "{model} ／ 画像 {count} 枚 ／ 入力 {width} × {height} ／ バッチ {batch}"
        ),
        "resource_ui_disclaimer": (
            "概算です。実際の使用量は変動するため、訓練の成功を保証しません。"
        ),
        "resource_ui_advice": (
            "設定の見直し"
        ),
        "resource_ui_ram_advice": (
            "RAM：画像枚数や画像サイズを減らす、他のアプリを終了することを検討してください。"
        ),
        "resource_ui_gpu_advice": (
            "GPU：バッチサイズを下げる、画像を小さくクロップする、モデルのチャネル数や深さを減らすことを検討してください。"
        ),
        "resource_ui_unknown_advice": (
            "容量を取得できない資源があります。使用状況を確認してから再試算してください。"
        ),
        "resource_ui_details": (
            "詳細・試算の前提"
        ),
        "resource_ui_parameters": (
            "パラメータ数"
        ),
        "resource_ui_weights": (
            "モデルの重み"
        ),
        "resource_ui_optimizer": (
            "最適化のための保存データ"
        ),
        "resource_ui_activations": (
            "中間データ（GPU 1台分または CPU）"
        ),
        "resource_ui_dataset": (
            "展開後の全画像・ラベル"
        ),
        "resource_ui_total": (
            "{name} の総容量"
        ),
        "resource_ui_not_sum": (
            "この内訳は必要量と単純合計できません。必要量には勾配、一時領域、余裕分なども含まれます。"
        ),
        "resource_ui_back": (
            "設定に戻る"
        ),
        "resource_ui_start": (
            "この設定で開始"
        ),
        "resource_ui_close": (
            "閉じる"
        ),
        "resource_available": "試算上は容量内",
        "resource_tight": "空き容量の余裕が少ない",
        "resource_insufficient": "空き容量不足の見込み",
        "resource_unknown": "取得できません",
        "training_resource_summary": (
            "{model} / ラベル済み画像 {count} 枚 / 入力 {width} × {height} / バッチ {batch}\n"
            "パラメータ数: {parameters}\n判定: {status}"
        ),
        "training_resource_memory": "{name}: 必要量 約 {required} / 現在の空き {available} / 総容量 {total}\n{status}",
        "training_resource_breakdown": (
            "内訳（余裕分を加算する前）: 重み {weights} / 最適化状態 {optimizer} / "
            "GPU 1台分または CPU の保存活性値 {activations} / 展開後の全画像・ラベル {dataset}"
        ),
        "training_resource_note": (
            "必要量は追加で使用する RAM・GPU メモリの概算です。FP32 を基準に逆伝播・一時領域・25% の余裕・実行時の固定領域を含めています。"
            "GPU の混合精度による削減は見込んでいません。実際の使用量は前処理や他のアプリなどで変わり、実行成功を保証しません。"
            "所要時間・ディスク容量は対象外です。開始時に再試算します。"
        ),
        "training_resource_advice": (
            "不足時はバッチサイズを下げる、小さな画像にクロップする、モデルのチャネル数・深さを減らす、"
            "他のアプリを終了することを検討してください。"
        ),
        "training_resource_continue": "資源不足の可能性、または空き容量を確認できない項目があります。この設定で訓練を開始しますか？",
        "oversampling_settings": "注目物体のオーバーサンプリング",
        "oversampling_enabled": "有効にする",
        "oversampling_strategy": "抽出方式",
        "oversampling_strategy_balanced": "クラス均等混合",
        "oversampling_strategy_ratio": "物体比率（従来方式）",
        "oversampling_target_classes": "注目クラス",
        "oversampling_saturation_ratio": "最大倍率に達する物体比率",
        "oversampling_maximum_multiplier": "最大抽出倍率",
        "oversampling_baseline_share": "通常抽出枠",
        "oversampling_minimum_pixels": "対象とみなす最小画素数",
        "oversampling_target_required": "有効にする場合は、注目クラスを1つ以上選択してください。",
        "training_preprocessing": "画像前処理",
        "edit_preprocessing": "編集・プレビュー…",
        "preprocessing_settings": "画像前処理パイプライン",
        "preprocessing_description": (
            "学習・検証・推論で共通して適用する決定論的な処理です。"
            "上から順に実行され、チェックを外した処理は設定を残したまま無効化できます。"
        ),
        "add_preprocessing": "追加",
        "remove_preprocessing": "削除",
        "move_up": "上へ",
        "move_down": "下へ",
        "restore_recommended_preprocessing": "推奨設定に戻す",
        "preprocessing_options": "選択した処理の設定",
        "preprocessing_original": "処理前",
        "preprocessing_result": "処理後",
        "preprocessing_normalization_note": (
            "データ拡張はこの画面の対象外です。"
            "チャンネルの平均・標準偏差は、この前処理を適用した画像から計算されます。"
        ),
        "preprocessing_preview_unavailable": "プレビューに使用できるプロジェクト画像がありません。",
        "preprocessing_none": "なし",
        "preprocessing_updated": "画像前処理設定を更新しました。",
        "model_input_size_summary": "入力寸法: {width} × {height}",
        "model_input_size_unavailable": "入力寸法: 未記録",
        "model_preprocessing_summary": "推論前処理: {pipeline}",
        "preprocessing_metadata_warning_title": "前処理情報の警告",
        "preprocessing_metadata_missing": (
            "このCheckpointには前処理メタ情報がありません。"
            "訓練時の設定を推測せず、前処理なしで推論します。"
        ),
        "preprocessing_clahe": "CLAHE (Lab Lチャンネル)",
        "preprocessing_gamma": "ガンマ補正",
        "preprocessing_brightness_contrast": "明るさ・コントラスト",
        "preprocessing_gaussian_blur": "ガウシアンぼかし",
        "preprocessing_median_blur": "メディアンぼかし",
        "preprocessing_unsharp_mask": "アンシャープマスク",
        "preprocessing_illumination_correction": "照明むら補正",
        "preprocessing_gray_world_white_balance": "Gray-Worldホワイトバランス",
        "preprocessing_option_clip_limit": "クリップ上限",
        "preprocessing_option_tile_grid_size": "タイル分割数",
        "preprocessing_option_gamma": "ガンマ",
        "preprocessing_option_contrast": "コントラスト",
        "preprocessing_option_brightness": "明るさ",
        "preprocessing_option_kernel_size": "カーネルサイズ",
        "preprocessing_option_sigma": "シグマ",
        "preprocessing_option_amount": "強度",
        "tooltip_preprocessing_clahe": "BGR画像をLab色空間へ変換し、色差を保ったままL（明度）チャンネルだけの局所コントラストを強調します。",
        "tooltip_preprocessing_gamma": "中間調の明るさを非線形に補正します。1.0では変化しません。",
        "tooltip_preprocessing_brightness_contrast": "画素値にコントラスト係数を掛けてから明るさを加算します。",
        "tooltip_preprocessing_gaussian_blur": "ガウス分布で平滑化し、高周波ノイズを抑えます。",
        "tooltip_preprocessing_median_blur": "近傍の中央値を使用し、ごま塩状ノイズを抑えます。",
        "tooltip_preprocessing_unsharp_mask": "ぼかした画像との差分を加えて輪郭を強調します。",
        "tooltip_preprocessing_illumination_correction": "LabのLチャンネルから低周波の背景明度を除き、照明むらを抑えます。",
        "tooltip_preprocessing_gray_world_white_balance": "各色チャンネルの平均が等しくなるように倍率を調整します。",
        "tooltip_preprocessing_option_clip_limit": "CLAHEで局所的なコントラスト増幅を制限する値です。",
        "tooltip_preprocessing_option_tile_grid_size": "画像を各方向に分割するタイル数です。",
        "tooltip_preprocessing_option_gamma": "1未満で暗く、1より大きい値で明るく補正します。",
        "tooltip_preprocessing_option_contrast": "1.0を基準とする画素値の倍率です。",
        "tooltip_preprocessing_option_brightness": "画素値へ加えるオフセット（-255～255）です。",
        "tooltip_preprocessing_option_kernel_size": "近傍処理に使用する奇数サイズです。偶数は次の奇数として処理されます。",
        "tooltip_preprocessing_option_sigma": "ガウス分布の標準偏差です。大きいほど広い範囲が影響します。",
        "tooltip_preprocessing_option_amount": "元画像へ加える高周波成分の強さです。",
        "runtime_settings": "実行設定",
        "optimization_settings": "最適化設定",
        "compute_device": "演算デバイス",
        "cpu": "CPU",
        "gpu": "GPU (CUDA)",
        "selected_gpus": "使用する GPU (複数選択可)",
        "optimizer": "オプティマイザ",
        "learning_rate": "学習率",
        "weight_decay": "重み減衰",
        "momentum": "モメンタム",
        "scheduler": "スケジューラ",
        "scheduler_none": "使用しない",
        "scheduler_step": "減衰間隔 (epoch)",
        "scheduler_gamma": "減衰率",
        "scheduler_tmax": "周期 (epoch)",
        "early_stopping": "早期終了を有効化",
        "early_stop_patience": "早期終了の待機エポック数",
        "early_stop_delta": "改善とみなす最小差",
        "checkpoint_settings": "チェックポイント選択",
        "checkpoint_save_policy": "保存方式",
        "checkpoint_best_only": "監視指標が改善した場合のみ保存",
        "checkpoint_every_epoch": "毎epoch保存",
        "checkpoint_monitor": "監視指標",
        "checkpoint_target_class": "対象クラス",
        "monitor_mean_iou": "Mean IoU",
        "monitor_macro_f1": "Macro F1",
        "monitor_pixel_accuracy": "Pixel Accuracy",
        "monitor_validation_loss": "Validation Loss",
        "monitor_class_iou": "指定クラスのIoU",
        "monitor_class_f1": "指定クラスのF1",
        "training_progress": "学習経過",
        "loss": "損失",
        "percent": "指標値 (%)",
        "validation_metrics": "検証指標",
        "aggregate_metrics": "集約指標",
        "class_metrics": "クラス別指標",
        "recommended_checkpoint_none": "推奨チェックポイント: まだありません",
        "recommended_checkpoint": "推奨チェックポイント: {path} — {metric} {score} (epoch {epoch})",
        "training_method": "学習方法",
        "training_mode_new": "新規学習",
        "training_mode_new_description": "現在のプロジェクトと設定から新しいモデルを学習します。",
        "training_mode_exact_resume": "学習を完全再開",
        "training_mode_exact_resume_description": "同一データと固定設定で、Optimizerなどの状態も引き継いで再開します。",
        "training_mode_warm_start": "既存モデルから追加学習",
        "training_mode_warm_start_description": "モデル重みだけを初期値とし、現在のデータと変更可能な学習条件で新しく学習します。",
        "training_checkpoint_source": "開始元Checkpoint",
        "training_checkpoint_information": "Checkpoint情報",
        "training_checkpoint_not_selected": "Checkpointを選択してください。",
        "training_checkpoint_summary": (
            "モデル: {model}\n完了epoch: {epoch}\n監視指標: {monitor} / {score}\n"
            "Optimizer: {optimizer}\nScheduler: {scheduler}\n前処理: {preprocessing}\nクラス: {classes}"
        ),
        "training_checkpoint_exact_available": "このCheckpointから完全再開できます。データ内容は開始時に最終確認します。",
        "training_checkpoint_warm_available": "このCheckpointのモデル重みから追加学習できます。",
        "training_checkpoint_incompatible": "このCheckpointは使用できません: {reason}",
        "training_checkpoint_reason_runtime_state_missing": "完全再開用の実行状態がありません",
        "training_checkpoint_reason_training_result_missing": "完了したepochがありません",
        "training_checkpoint_reason_unsupported_state_version": "実行状態の形式に対応していません",
        "training_checkpoint_reason_early_stopping": "早期終了済みです",
        "training_checkpoint_reason_task": "semantic segmentationのCheckpointではありません",
        "training_checkpoint_reason_model": "対応していないモデルです",
        "training_checkpoint_reason_classes": "現在のプロジェクトと有効クラス値の順序が異なります",
        "training_checkpoint_reason_input": "入力メタ情報またはデータ指紋がありません",
        "switch_to_warm_start": "既存モデルから追加学習へ切り替える",
        "additional_epochs": "追加epoch",
        "training_epoch_projection": "完了 {completed} + 追加 {additional} = 終了予定 {total} epoch",
        "training_output_directory": "出力先",
        "start_new_training": "新規学習を開始",
        "start_exact_resume": "epoch {epoch}から学習を再開",
        "start_warm_training": "既存モデルから追加学習を開始",
        "resume_checkpoint_none": "最新の継続学習状態: まだありません",
        "resume_checkpoint": "最新の継続学習状態: {path} (epoch {epoch})",
        "continue_latest_training": "最新状態から継続学習",
        "training_output_not_empty": "出力先には空のディレクトリまたは存在しないディレクトリを指定してください。",
        "training_checkpoint_load_error": "訓練Checkpointの読込エラー",
        "training_resume_anchor_log": "epoch {epoch}のCheckpoint値を学習経過の接続点として追加しました。",
        "training_resume_runtime_warning": "継続状態の調整: {warning}",
        "training_resume_warning_amp_device_adapted": "演算デバイスの変更に合わせてAMP scalerを初期化しました。",
        "training_resume_warning_cuda_rng_gpu_count_adapted": "選択GPU数に合わせてCUDA乱数状態を調整しました。",
        "training_resume_warning_cuda_rng_cpu": "CPU実行のためCUDA乱数状態は復元しませんでした。",
        "training_resume_warning_dataloader_count_adapted": "現在のDataLoader数に合わせて乱数状態を調整しました。",
        "training_exact_data_mismatch": (
            "画像、ラベル、クラス、前処理、または分割条件が開始元と異なります。"
            "完全再開ではなく、既存モデルから追加学習を選択してください。"
        ),
        "select_gpu": "GPU を選択した場合は、使用する GPU を少なくとも1つ選択してください。",
        "training_settings_updated": "{model} の訓練詳細設定を更新しました。",
        "training_started_log": "{model} の訓練を開始しました（ラベル済み画像: {count} 枚）。進捗CSV: {csv}",
        "training_stop_requested": "訓練の停止を要求しました。",
        "training_finished_log": "訓練が終了しました。進捗CSV: {csv}",
        "mid_layers": "中間層数",
        "mid_stride": "中間層ストライド",
        "model_image_size": "入力画像サイズ",
        "unet_base_channels": "U-Net 基底チャンネル数",
        "unet_depth": "U-Net 深さ",
        "model_backbone": "バックボーン",
        "pretrained_backbone": "事前学習済み重みを使用",
        "context_module": "マルチスケール特徴抽出",
        "normalization": "正規化方式",
        "normalization_none": "正規化なし",
        "normalization_group": "グループ正規化",
        "normalization_instance": "インスタンス正規化",
        "normalization_batch": "バッチ正規化",
        "activation": "活性化関数",
        "tooltip_model_backbone": (
            "DeepLabV3+の特徴抽出器です。Xceptionは従来構造、ResNetは事前学習済み重みを利用できます。"
        ),
        "tooltip_pretrained_backbone": (
            "ResNetのImageNet事前学習済み重みから開始します。初回利用時には重みのダウンロードが必要です。"
        ),
        "tooltip_context_module": (
            "ASPPはdilation率ごとに独立した畳み込みを使用します。KSASPPは1つのSeparable畳み込みを共有し、"
            "パラメータ数を削減します。精度と根長誤差を比較して選択してください。"
        ),
        "tooltip_mid_layers": "XceptionバックボーンのMiddle Flowブロック数です。増やすと表現力と計算量が増えます。推奨値は16です。",
        "tooltip_mid_stride": "DeepLabV3+内部の出力ストライドです。小さい値ほど細部を保持しますが、GPUメモリ使用量が増えます。推奨値は16です。",
        "tooltip_model_image_size": "ViTへ入力する正方形画像の一辺です。大きいほど細部を扱えますが、計算量とメモリ使用量が増えます。",
        "tooltip_unet_base_channels": (
            "U-Netの最初の層で使用する特徴チャンネル数です。大きいほど表現力とGPUメモリ使用量が増えます。標準値は64です。"
        ),
        "tooltip_unet_depth": (
            "U-NetでMaxPoolによる縮小を行う段数です。標準値は4です。深くすると受容野と計算量が増えます。"
        ),
        "tooltip_normalization": (
            "特徴量の正規化方式です。小さいバッチでも安定しやすいグループ正規化を推奨します。"
        ),
        "tooltip_activation": "各畳み込みブロックで使用する活性化関数です。通常はReLUを推奨します。",
        "tooltip_batch_size": "1回の更新で処理する画像数です。大きいほどGPUメモリを消費します。推奨初期値は4です。",
        "tooltip_compute_device": "訓練をCPUまたはCUDA対応GPUのどちらで実行するかを選択します。",
        "tooltip_selected_gpus": "訓練に使用するGPUを選択します。複数選択時はDataParallelで処理し、最初のGPUが主デバイスになります。",
        "tooltip_optimizer": "モデルの重みを更新する方式です。一般的な初期値としてAdamWを推奨します。",
        "tooltip_learning_rate": "1回の更新で重みを変化させる大きさです。大きすぎると不安定になり、小さすぎると収束が遅くなります。",
        "tooltip_weight_decay": "過学習を抑えるために重みに加える正則化の強さです。",
        "tooltip_momentum": "SGDで過去の更新方向を引き継ぐ割合です。推奨値は0.9です。",
        "tooltip_scheduler": "学習の進行に応じて学習率を変更する方法です。不要な場合は「使用しない」を選択します。",
        "tooltip_scheduler_step": "StepLRで学習率を減衰させるエポック間隔です。",
        "tooltip_scheduler_gamma": "StepLRで更新時に学習率へ掛ける倍率です。0.1なら10分の1になります。",
        "tooltip_scheduler_tmax": "CosineAnnealingLRで学習率が最小値へ到達するまでのエポック数です。",
        "tooltip_early_stopping": "選択した監視指標が改善しない状態が続いた場合に訓練を自動終了します。",
        "tooltip_early_stop_patience": "監視指標の改善を待つ最大エポック数です。",
        "tooltip_early_stop_delta": "この値を超える変化だけを改善として扱います。損失では減少量、その他の指標では増加量です。",
        "tooltip_checkpoint_save_policy": "毎epoch保存するか、監視指標が改善したepochだけ保存するかを選択します。",
        "tooltip_checkpoint_monitor": "チェックポイントの推奨判定と早期終了に使用する検証指標です。",
        "tooltip_checkpoint_target_class": "クラス別IoUまたはF1を監視する場合の対象クラスです。",
        "model_structure_output": "モデル構造の出力",
        "view_model_structure": "モデル構造を表示",
        "export_advanced_model_structure": "高度な形式でモデル構造を出力…",
        "model_structure_view": "モデル構造",
        "model_structure_summary": (
            "モデル: {model}（{implementation}）\n入力画像: {width} × {height} px　出力クラス数: {classes}\n"
            "総パラメータ数: {total}　訓練対象: {trainable}"
        ),
        "model_architecture_summary": "構造設定: {settings}",
        "recommended_defaults": "推奨初期値",
        "model_structure_tree_help": ("モデルは複数の処理ブロックから構成されています。項目を展開すると、各ブロックに含まれる層を確認できます。"),
        "model_block": "ブロック／層",
        "layer_type": "種類",
        "direct_parameters": "この層のパラメータ数",
        "subtree_parameters": "配下を含むパラメータ数",
        "expand_all": "すべて展開",
        "collapse_all": "すべて折りたたむ",
        "model_structure_error": "モデル構造の表示エラー",
        "export_onnx": "ONNX形式",
        "export_tfevent": "TensorBoard tfevent形式",
        "export_model_structure": "モデル構造を出力…",
        "select_export_directory": "モデル出力フォルダを選択",
        "select_output_format": "少なくとも1つの出力形式を選択してください。",
        "model_exported": "モデル構造を出力しました: {path}",
        "model_exported_log": "モデル構造を出力しました: {path}",
        "model_export_error": "モデル出力エラー",
        "epochs": "エポック数",
        "batch_size": "バッチサイズ",
        "start_training": "訓練を開始",
        "stop_training": "訓練を停止",
        "training_execution": "訓練の実行",
        "training_status": "訓練状態",
        "training_idle": "待機中",
        "training_running": "訓練実行中",
        "training_completed": "訓練が完了しました",
        "training_requires_labels": "訓練には少なくとも2枚のラベル済み画像が必要です。",
        "training_started": "モデル訓練を開始しました",
        "training_error": "訓練エラー",
        "inference_setup": "推論設定",
        "loaded_model": "読込み済みモデル",
        "no_model_loaded": "モデル未読込み",
        "prediction_scope": "対象画像",
        "current_image_only": "現在の画像",
        "unlabeled_images": "未ラベル画像",
        "all_images": "すべての画像",
        "run_preview": "プレビューを実行",
        "apply_preview": "プレビューをラベルへ反映",
        "preview_ready": "{count} 枚の推論プレビューを作成しました",
        "no_preview": "反映できる推論プレビューはありません。",
        "apply_preview_confirmation": "{count} 枚の推論結果をラベルとして保存します。続行しますか？",
        "inference_applied": "{count} 枚の推論結果を保存しました",
        "analysis_setup": "解析設定",
        "run_analysis": "解析を実行",
        "analysis_empty": "解析できるラベルがありません。",
        "analysis_complete": "{count} 枚のラベルを解析しました",
        "class_name": "クラス",
        "labeled_pixels": "ラベル画素数",
        "area_ratio": "面積比 (%)",
        "images_present": "含まれる画像数",
        "register_script": "Python スクリプトを登録…",
        "no_registered_scripts": "登録済みスクリプトはありません",
        "select_script": "Python スクリプトを選択",
        "python_scripts": "Python スクリプト (*.py)",
        "script_registered": "スクリプトを登録しました: {name}",
        "script_registration_error": "スクリプト登録エラー",
        "run_script": "スクリプトを実行",
        "run_script_confirmation": (
            "「{name}」を実行します。登録したスクリプトは、このコンピューター上で任意の操作を実行できます。"
            "信頼できるスクリプトだけを実行してください。"
        ),
        "script_running": "スクリプトを実行中: {name}",
        "script_failed": "スクリプトの実行に失敗しました",
        "script_finished": "スクリプトを完了しました: {name}",
        "script_mask_applied": "スクリプトのマスク出力を適用しました",
        "script_error": "スクリプトエラー",
        "project": "プロジェクト",
        "status": "状態",
        "current_image": "現在の画像",
        "tool_settings": "ツール設定",
        "brush_radius": "ブラシ半径",
        "color_tolerance": "類似色許容",
        "show_mask_overlay": "マスクを重ねて表示",
        "overlay_opacity": "重ね表示",
        "classes": "クラス",
        "images": "画像一覧",
        "show_thumbnails": "サムネイル表示",
        "no_project": "プロジェクト未読み込み",
        "open_project": "プロジェクトを開く",
        "save": "保存",
        "undo": "元に戻す",
        "redo": "やり直す",
        "previous_image": "前の画像",
        "next_image": "次の画像",
        "copy_previous": "前フレームからコピー",
        "reload_classes": "クラス定義を再読み込み",
        "load_model": "学習済みモデルを読み込む",
        "run_inference": "現在の画像を推論",
        "tools": "ツール",
        "semi_automatic": "半自動補助",
        "model_assistance": "モデル推論支援",
        "brush": "ブラシ (B)",
        "eraser": "消しゴム (E)",
        "flood_fill": "塗りつぶし (F)",
        "smart_select": "類似色選択 (S)",
        "select_grabcut": "GrabCut (G)",
        "select_image_folder": "画像フォルダを選択",
        "select_label_folder": "ラベル保存フォルダを選択",
        "select_class_file": "クラス定義 JSON を選択",
        "select_model_file": "学習済みモデルを選択",
        "checkpoint_files": "学習チェックポイント (*.zip)",
        "json_files": "JSON (*.json)",
        "load_error": "読み込みエラー",
        "model_error": "モデルエラー",
        "inference_error": "推論エラー",
        "no_images": "画像が見つかりませんでした",
        "progress": "{labeled}/{total} 枚ラベル済み",
        "image_position": "{current}/{total}: {name}",
        "saved": "保存しました: {name}",
        "copy": "コピー",
        "no_previous_mask": "前の画像のマスクがありません。先に1枚保存してください。",
        "copied_previous_mask": "前フレームのマスクをコピーしました",
        "class_definition": "クラス定義",
        "no_class_file": "クラス定義ファイルが設定されていません。",
        "classes_reloaded": "クラス定義を再読み込みしました",
        "unsaved_changes": "未保存の変更",
        "discard_changes": "変更が保存されていません。破棄して続行しますか？",
        "model_loaded": "モデルを読み込みました: {name}",
        "model_not_loaded": "先に学習済みモデルを読み込んでください。",
        "checkpoint_required": "モデル評価には、モデルのメタ情報を含む学習チェックポイント（.zip）が必要です。",
        "checkpoint_task_mismatch": "チェックポイントのタスクはセマンティックセグメンテーションではありません: {task}",
        "inference_complete": "モデル推論結果をマスクに適用しました",
        "model_class_mismatch": "モデルのクラス値 {model_values} はプロジェクトのクラス値 {project_values} と一致しません。",
        "applied_flood_fill": "塗りつぶしを適用しました",
        "applied_smart_select": "類似色領域を適用しました",
        "applied_grabcut": "GrabCut を適用しました",
    },
    "en": {
        "window_title": "IRAE",
        "language": "Language",
        "language_japanese": "日本語",
        "language_english": "English",
        "scripts": "Scripts",
        "crop": "Crop",
        "crop_tool_title": "Image crop",
        "crop_source": "Source folder",
        "crop_destination": "Destination folder",
        "crop_size": "Crop size",
        "crop_padding": "Pad image edges",
        "crop_padding_tooltip": (
            "When enabled, image edges are reflection-padded. When disabled, trailing crops overlap to preserve the output size."
        ),
        "run": "Run",
        "select_directory": "Select directory",
        "crop_invalid_source": "Select a valid source folder.",
        "crop_invalid_destination": "Select a destination folder.",
        "crop_invalid_size": "Enter a crop size of 1 or greater.",
        "crop_failed": "Cropping failed: {error}",
        "crop_finished": "Cropping completed. Wrote {count} images.",
        "workspace_project": "Project",
        "workspace_annotation": "Annotation",
        "workspace_training": "Model training",
        "workspace_inference": "Model use",
        "workspace_analysis": "Analysis",
        "analysis_profile": "Analysis template",
        "analysis_profile_fine_root": "Fine-root dynamics (recommended)",
        "analysis_profile_generic": "General semantic segmentation",
        "analysis_settings": "Analysis settings…",
        "root_classes": "Classes treated as roots",
        "pixel_size_x_mm": "Horizontal pixel size (mm/pixel)",
        "pixel_size_y_mm": "Vertical pixel size (mm/pixel)",
        "calibration_status": "Pixel-dimension calibration",
        "calibration_unset": "Uncalibrated (use px)",
        "calibration_manual": "Manually calibrated",
        "calibration_metadata": "Calibrated from image metadata",
        "tooltip_calibration_status": (
            "Millimetres and mm² are used only for verified calibration. Uncalibrated projects fall back to px even when the stored default is 1.0."
        ),
        "minimum_component_area_mm2": "Minimum component area (mm²)",
        "timestamp_pattern": "Timestamp regular expression",
        "timestamp_format": "Timestamp format",
        "group_pattern": "Series-group regular expression",
        "trend_method": "Trend extraction",
        "trend_window": "Trend window",
        "trend_moving_average": "Moving average",
        "trend_none": "None",
        "tooltip_root_classes": "Selected classes are combined into one root foreground for analysis.",
        "tooltip_pixel_size": "Physical size represented by one image pixel, in millimetres.",
        "calculate_pixel_size_from_dpi": "Calculate pixel size from image metadata",
        "tooltip_calculate_pixel_size_from_dpi": (
            "Calculate horizontal and vertical pixel sizes from DPI, or from XResolution, YResolution, and ResolutionUnit."
        ),
        "no_image_for_dpi": "There is no target image from which to read resolution metadata. Select an image folder first.",
        "dpi_not_available": "{name} has no usable DPI or physically calibrated resolution metadata.",
        "dpi_calibration_applied": (
            "Calculated pixel dimensions from {name} DPI (X={dpi_x}, Y={dpi_y}).\n"
            "X={pixel_x} mm/pixel, Y={pixel_y} mm/pixel\n"
            "DPI can be print metadata, so verify it against a known physical scale."
        ),
        "tooltip_minimum_component_area": "Connected regions below this projected area are removed as noise. Use zero to disable filtering.",
        "tooltip_timestamp_pattern": (
            "Regular expression used to extract a timestamp from each filename. The first capture group is used; leave empty to disable timestamps."
        ),
        "tooltip_timestamp_format": "Python strptime format used to parse the extracted text, for example %Y%m%d.",
        "tooltip_group_pattern": (
            "Regular expression used to extract a tube, observation window, or other series ID from a filename. "
            "The first capture group is used as the series name."
        ),
        "tooltip_trend_method": "Method used to extract a display trend. Raw measurements are always retained in CSV output.",
        "tooltip_trend_window": "Number of observations in the moving average. Even values are increased to the next odd value.",
        "root_class_required": "Select at least one class to treat as a root for fine-root analysis.",
        "probability_refinement_settings": "Probability-field refinement…",
        "probability_refinement": "Probability-field refinement",
        "refinement_summary_disabled": "Disabled (use raw argmax)",
        "refinement_summary_enabled": "Enabled for {count} class(es)",
        "prediction_result_mode": "Prediction mask",
        "raw_prediction": "Raw argmax",
        "refined_prediction": "Probability-field refinement (enabled classes)",
        "probability_display": "Display",
        "probability_display_probability": "Softmax probability heatmap",
        "probability_display_raw": "Selected class in raw argmax",
        "probability_display_refined": "Selected class after refinement",
        "probability_display_added": "Regions added by refinement",
        "probability_display_removed": "Regions removed by refinement",
        "probability_display_seeds": "Strong seeds",
        "refinement_diagnostics_summary": (
            "Refinement v{version}: seeds {seeds}px / grown {grown}px / added {added}px / removed {removed}px / components removed {components}"
        ),
        "refinement_not_enabled_for_class": "Probability-field refinement is disabled for this class.",
        "probability_refinement_description": (
            "Grow only locally prominent weak-probability regions connected to strong seeds. "
            "Raw softmax probabilities and the argmax mask remain unchanged."
        ),
        "refinement_class": "Target class",
        "refinement_method": "Refinement method",
        "refinement_method_legacy": "Legacy (local thresholds and strong seeds)",
        "refinement_method_adaptive": "Adaptive gradient (weak seeds and growth budgets)",
        "refinement_adaptation_strength": "Adaptation to field strength",
        "refinement_gradient_limit": "Downhill gradient limit (probability / local radius)",
        "refinement_growth_budget": "Base growth budget (local-radius units)",
        "refinement_weak_seed_enabled": "Recover from supported weak seeds",
        "refinement_weak_competition_tolerance": "Weak-field competition tolerance",
        "refinement_weak_seed_threshold": "Weak-seed probability threshold",
        "refinement_weak_seed_prominence": "Weak-seed local prominence",
        "refinement_weak_seed_minimum_pixels": "Minimum weak-core area (px)",
        "refinement_weak_seed_minimum_area_mm2": "Minimum weak-core area (mm²; zero uses px)",
        "refinement_shape_constraint": "Require elongated weak seeds",
        "refinement_minimum_elongation": "Minimum elongation L²/A",
        "refinement_shape_unavailable": "Shape constraints apply in fine-root analysis. General analysis retains the settings without applying them.",
        "refinement_advanced": "Show advanced adaptive settings",
        "tooltip_refinement_method": "Select the new method independently for each class while retaining the legacy method.",
        "tooltip_refinement_adaptation_strength": "Tighten thresholds in strong fields and relax them in weak fields. Zero still applies gradient limits and budgets.",
        "tooltip_refinement_gradient_limit": "Reject moves whose downhill probability slope exceeds this value. Higher limits cross steeper boundaries.",
        "tooltip_refinement_growth_budget": "Base allowance for accumulated path cost from a seed. Increased in weak fields and decreased in strong fields.",
        "tooltip_refinement_weak_seed_enabled": "Recover locally prominent, sufficiently large weak cores even without strong seeds.",
        "tooltip_refinement_weak_competition_tolerance": "Allowed deficit to other classes in weak fields. Must be at least the ordinary competition tolerance.",
        "tooltip_refinement_weak_seed_threshold": "Raw probability required for weak seeds, between the absolute floor and strong-seed threshold.",
        "tooltip_refinement_weak_seed_prominence": "Minimum excess of lightly smoothed probability above the local mean. Uniform uncertain regions cannot seed growth.",
        "tooltip_refinement_weak_seed_minimum_pixels": "Required weak-core area before growth, in source pixels. At least two model-output pixels are always required.",
        "tooltip_refinement_weak_seed_minimum_area_mm2": "Physical weak-core area with verified calibration. Zero uses the pixel setting.",
        "tooltip_refinement_shape_constraint": "Check weak-core elongation in fine-root analysis. Strong seeds and the entire final mask are not shape-filtered.",
        "tooltip_refinement_minimum_elongation": "Compute L²/A from skeleton length L and area A. Higher values require more elongated weak cores.",
        "probability_display_weak_seeds": "Weak seeds",
        "probability_display_strength": "Field strength (index)",
        "probability_display_gradient": "Downhill gradient (maximum over 8 neighbors)",
        "probability_display_threshold": "Effective growth threshold",
        "probability_legend_strength": "Field strength 0–1 (not probability of correctness)",
        "probability_legend_gradient": "Probability / local radius (colors saturate at the limit; cursor shows actual values)",
        "probability_legend_threshold": "Probability threshold used for growth, 0–1",
        "probability_diagnostic_cursor": "{name}: {value}",
        "refinement_adaptive_summary": "Method: {method} / weak seeds {weak}px",
        "refinement_protected_class": "(protected)",
        "refinement_enabled": "Enable refinement for this class",
        "refinement_high_threshold": "Strong-seed threshold",
        "refinement_grow_threshold": "Growth-threshold ceiling",
        "refinement_absolute_floor": "Absolute probability floor",
        "refinement_local_k": "Local standard-deviation factor k",
        "refinement_competition_tolerance": "Class-competition tolerance",
        "refinement_local_radius_px": "Local radius (px)",
        "refinement_local_radius_mm": "Local radius (mm; zero uses px)",
        "refinement_minimum_pixels": "Minimum connected area (px)",
        "refinement_minimum_area_mm2": "Minimum connected area (mm²; zero uses px)",
        "refinement_physical_enabled": "Verified pixel dimensions are available, so configured mm and mm² values take precedence.",
        "refinement_physical_disabled": "Pixel dimensions are uncalibrated; radius and area use pixel values.",
        "tooltip_refinement_enabled": "Apply refinement to the derived mask only when explicitly enabled for this class.",
        "tooltip_refinement_high_threshold": "Pixels at or above this probability that also beat all other classes become growth seeds.",
        "tooltip_refinement_grow_threshold": "Upper limit of the local adaptive threshold. Lower values recover weaker extensions more readily.",
        "tooltip_refinement_absolute_floor": "Pixels below this probability are never included, even when locally prominent.",
        "tooltip_refinement_local_k": "Standard-deviation multiplier added to the local mean. Higher values retain only stronger local contrast.",
        "tooltip_refinement_competition_tolerance": "Permitted deficit to another class at growth boundaries. Excessive values can cause leakage.",
        "tooltip_refinement_local_radius_px": "Source-image radius used for local statistics when uncalibrated or when the mm value is zero.",
        "tooltip_refinement_local_radius_mm": "Physical radius used for calibrated images. Zero falls back to the pixel setting.",
        "tooltip_refinement_minimum_pixels": "Connected components below this source-aligned pixel area are removed. Zero disables filtering.",
        "tooltip_refinement_minimum_area_mm2": "Physical minimum area for calibrated images. Zero falls back to the pixel setting.",
        "analysis_source": "Analysis source",
        "analysis_source_manual": "Manual labels",
        "analysis_source_prediction": "Model predictions",
        "analysis_workspace_description": (
            "Choose a mask source and analysis template. Fine-root analysis calculates calibrated root length, projected area, and trends."
        ),
        "time_series_registration": "Time-series image registration",
        "image_registration_tool": "Image registration…",
        "registration_tool_title": "Image registration",
        "registration_input_settings": "Input and series settings",
        "registration_source_directory": "Input image directory",
        "include_subdirectories": "Include images in subdirectories",
        "registration_output_directory": "Result output directory",
        "registration_quality_settings": "Registration and quality settings",
        "registration_invalid_source": "Select a valid input image directory.",
        "registration_no_images": "The input directory contains no supported images.",
        "registration_output_required": "Select an output directory for registration results.",
        "enable_registration": "Register images before analysis",
        "registration_strategy": "Reference image",
        "registration_strategy_sequential": "Previous accepted image (recommended)",
        "registration_strategy_fixed": "Fixed first image",
        "use_common_valid_region": "Analyze only the common valid region across all time points (recommended)",
        "bidirectional_quality_check": "Check forward/reverse consistency",
        "registration_failure_policy": "On poor quality",
        "registration_failure_exclude": "Exclude the image and continue",
        "registration_failure_stop": "Stop registration",
        "show_advanced_quality_settings": "Show advanced quality settings",
        "minimum_ecc_score": "Minimum ECC score",
        "maximum_translation_px": "Maximum translation (px)",
        "maximum_round_trip_error_px": "Maximum round-trip error (px)",
        "prepare_registration": "Run and inspect registration",
        "registration_preview": "Preview registration results",
        "export_registration_results": "Export registration results…",
        "select_registration_output_directory": "Select registration output directory",
        "registration_output_overwrite_confirmation": (
            "The destination contains registration results. Overwrite existing aligned images, masks, and quality files?"
        ),
        "registration_export_complete": "Exported {series} series and {files} registration files to {path}",
        "registration_export_error": "Registration export error",
        "registration_reference": "Reference",
        "ecc_score": "ECC score",
        "translation_px": "Translation X, Y (px)",
        "rotation_degrees": "Rotation (degrees)",
        "scale": "Scale X, Y",
        "round_trip_error_px": "Round-trip error (px)",
        "registration_status_reference": "Reference",
        "registration_status_included": "Included",
        "registration_status_excluded": "Excluded for poor quality",
        "registration_status_error": "Registration error",
        "registration_summary": "Series: {series}　Included: {included}　Excluded: {excluded}　Minimum common region: {common}%",
        "registration_reference_view": "First image in series",
        "registration_aligned_view": "Aligned image",
        "registration_overlay_view": "Overlay (red is outside the common region)",
        "registration_progress": "Registering time-series images…",
        "registration_progress_detail": "Processing {group}: {name}",
        "registration_cancelled": "Image registration was cancelled.",
        "registration_error": "Image registration error",
        "registration_no_valid_frames": "No images satisfied the registration quality criteria.",
        "registration_common_region_empty": 'Series "{group}" has no valid region shared by all included time points.',
        "cancel": "Cancel",
        "tooltip_registration_strategy": (
            "Use the previous accepted image to preserve similarity as the subject changes over time. "
            "Only matrices are accumulated, and each original image is warped once into the final coordinates."
        ),
        "tooltip_common_valid_region": (
            "Restrict measurements, including area-ratio denominators, to the intersection of real source pixels across all aligned images."
        ),
        "tooltip_bidirectional_quality_check": (
            "Compose previous-to-current and current-to-previous transforms and use the return-to-origin error as a quality check."
        ),
        "tooltip_registration_failure_policy": (
            "Exclude an image or stop the operation when its ECC score, translation, or round-trip error fails a threshold."
        ),
        "tooltip_minimum_ecc_score": (
            "Minimum adjacent-image similarity. Values closer to one are more similar. The recommended initial value is 0.8."
        ),
        "tooltip_maximum_translation_px": "Maximum allowed translation between adjacent images. Adjust it to the image-acquisition conditions.",
        "tooltip_maximum_round_trip_error_px": (
            "Maximum distance that image corners may deviate from their origin after forward and reverse transforms."
        ),
        "image": "Image",
        "series_group": "Series",
        "capture_time": "Capture time",
        "root_length_mm": "Root length (mm)",
        "projected_area_mm2": "Projected area (mm²)",
        "root_length_density": "Length / observed area (mm/cm²)",
        "trend_root_length_mm": "Root-length trend (mm)",
        "observation_index": "Observation",
        "measurement": "Measurement",
        "fine_root_trend": "Fine-root trend",
        "fine_root_analysis_summary": "{images} images　Mean root length: {length} mm　Mean projected area: {area} mm²　Mean area ratio: {ratio}%",
        "generic_analysis_summary": "Analyzed {images} images / {pixels} pixels",
        "export_analysis_csv": "Select analysis CSV path",
        "model_use_setup": "Shared model setup",
        "model_use_description": (
            "Choose a purpose. Model evaluation, class probability, and prediction statistics never modify manual labels. "
            "Labels are changed only after explicit confirmation in Annotation assistance."
        ),
        "model_evaluation": "Model evaluation",
        "model_statistics": "Prediction statistics",
        "class_probability": "Class probability",
        "open_class_probability": "Open class probability",
        "probability_description": (
            "Select an image and class to inspect its pixel-wise prediction probability on a fixed 0–100% scale."
        ),
        "probability_calibration_warning": (
            "Values are uncalibrated softmax probabilities. They do not guarantee the actual probability of correctness or calibrated confidence."
        ),
        "probability_image": "Image",
        "probability_class": "Class",
        "probability_overlay_source": "Overlay the heatmap on the source image",
        "probability_heatmap_opacity": "Heatmap opacity",
        "show_probability": "Show class probability",
        "probability_summary": "Minimum: {minimum}%　Mean: {mean}%　Maximum: {maximum}%",
        "probability_cursor": "Position: ({x}, {y})　Probability: {probability}%　Predicted class: {predicted}",
        "probability_cursor_none": "Move the pointer over the image to inspect pixel probabilities.",
        "probability_ready": "Displayed class probabilities for {name}",
        "probability_error": "Class-probability display error",
        "probability_export_classes": "Classes to export",
        "probability_selected_class": "Displayed class",
        "probability_all_classes": "All classes",
        "probability_export_format": "Probability output format",
        "probability_format_npz": "Compressed NPZ (float32)",
        "probability_format_png16": "16-bit PNG",
        "probability_format_both": "Compressed NPZ and 16-bit PNG",
        "probability_output_directory": "Probability output directory",
        "select_probability_output_directory": "Select class-probability output directory",
        "overwrite_existing_probabilities": "Overwrite existing probability outputs",
        "probability_export_size_warning": (
            "Exporting all images and classes at source resolution can produce very large output files."
        ),
        "export_probability_data": "Export class probabilities",
        "probability_output_directory_required": "Select a class-probability output directory.",
        "probability_export_complete": (
            "Saved {count} images and {files} files (reused predictions: {reused}, additional inference: {inferred}) to {path}"
        ),
        "probability_export_error": "Class-probability export error",
        "probability_output_exists": "Probability output already exists. Enable overwrite or select another directory.\n{path}",
        "prediction_image_export": "Prediction image export",
        "prediction_export_description": (
            "Run model inference and save PNG images to any directory without applying them to annotation labels. "
            "Results from the latest model evaluation or prediction-statistics run are reused without inference. "
            "Outputs are stored in format-specific color and class_id subdirectories."
        ),
        "open_prediction_export": "Save prediction images…",
        "last_model_result": "Latest evaluation/statistics result (no inference)",
        "prediction_cache_ready": "The predictions for {count} images from the latest operation are ready to save.",
        "no_cached_prediction_result": "There is no recent evaluation or prediction-statistics result to save.",
        "prediction_output_directory": "Output directory",
        "select_prediction_output_directory": "Select prediction output directory",
        "prediction_image_format": "Output image format",
        "prediction_format_color": "Color image (recommended)",
        "prediction_format_class_id": "Class-ID image",
        "prediction_format_both": "Color and class-ID images",
        "overwrite_existing_predictions": "Overwrite existing prediction images",
        "export_prediction_images": "Run inference and save images",
        "prediction_output_directory_required": "Select a prediction output directory.",
        "prediction_export_complete": (
            "Saved {count} images and {files} files (reused predictions: {reused}, additional inference: {inferred}) to {path}"
        ),
        "prediction_export_complete_short": "Saved predictions for {count} images",
        "prediction_export_error": "Prediction image export error",
        "prediction_output_exists": "An output file already exists. Enable overwrite or select another directory.\n{path}",
        "annotation_assistance": "Annotation assistance",
        "evaluation_description": "Compare predictions with manually labeled images. Use this workflow to verify accuracy before adopting a model.",
        "run_evaluation": "Evaluate labeled images",
        "evaluation_requires_labels": "Model evaluation requires at least one manually labeled image.",
        "evaluation_complete": "Evaluated the model on {count} images",
        "evaluation_error": "Model evaluation error",
        "evaluation_summary": "Scope: {images} images / {pixels} pixels　Accuracy: {accuracy}%　mIoU: {miou}%　Mean F1: {f1}%",
        "evaluation_comparison_summary": (
            "Scope: {images} images / {pixels} pixels ({excluded} tuning image(s) excluded)\n"
            "Raw — Accuracy {raw_accuracy}% / mIoU {raw_miou}% / Macro F1 {raw_f1}%\n"
            "Refined — Accuracy {refined_accuracy}% / mIoU {refined_miou}% / Macro F1 {refined_f1}%"
        ),
        "evaluation_only_tuning_images": "All labeled images are reserved for refinement tuning. Keep separate images for final evaluation.",
        "suggest_refinement_settings": "Suggest refinement from tuning images…",
        "refinement_tuning_images": "Refinement tuning images",
        "refinement_tuning_description": (
            "Select labeled images used only for parameter search. Selected images are excluded from final model evaluation."
        ),
        "refinement_tuning_required": "Select at least one image.",
        "refinement_tuning_split_required": "At least two labeled images are required, and at least one must remain separate for final evaluation.",
        "refinement_tuning_progress": "Preparing cached probabilities and labels for tuning…",
        "refinement_parameter_search": "Running the deterministic class-parameter search…",
        "refinement_tuning_error": "Refinement suggestion error",
        "refinement_suggestion_title": "Probability-field refinement suggestion",
        "refinement_suggestion_intro": "Results on {count} tuning image(s):",
        "refinement_suggestion_class": (
            "{name}: raw IoU {raw}% → refined IoU {refined}% / Precision {precision}% / false-positive components {components} / {action}"
        ),
        "refinement_suggestion_enable": "suggest refinement",
        "refinement_suggestion_disable": "suggest no refinement because IoU did not improve",
        "refinement_suggestion_apply_question": "Apply this suggestion to the project settings? Use Save on the Project tab to persist it.",
        "refinement_suggestion_applied": (
            "The suggestion was applied to the current project form. "
            "Tuning images will be excluded from final evaluation."
        ),
        "manual_pixels": "Manual pixels",
        "predicted_pixels": "Predicted pixels",
        "precision": "Precision (%)",
        "recall": "Recall (%)",
        "f1_score": "F1 (%)",
        "mean_iou_class": "IoU (%)",
        "confusion_matrix": "Confusion matrix (rows: manual, columns: predicted)",
        "raw_metric": "Raw: {metric}",
        "refined_metric": "Refined: {metric}",
        "raw_confusion_matrix": "Raw confusion matrix (rows: manual, columns: predicted)",
        "refined_confusion_matrix": "Refined confusion matrix (rows: manual, columns: predicted)",
        "model_statistics_description": (
            "Calculate per-image and per-class pixel counts and area ratios from prediction masks. "
            "Labels are never created or modified. Detailed research data can be exported to CSV."
        ),
        "run_model_statistics": "Infer and calculate statistics",
        "model_statistics_complete": "Calculated prediction statistics for {count} images",
        "model_statistics_error": "Prediction statistics error",
        "model_statistics_summary": "Scope: {images} images / {pixels} pixels",
        "annotation_assistance_description": (
            "Review model predictions as annotation drafts. Label files change only when Apply preview to labels is explicitly selected."
        ),
        "annotation_assistance_setup": "Annotation-assistance scope",
        "export_csv": "Export CSV…",
        "export_evaluation_csv": "Select model-evaluation CSV path",
        "export_model_statistics_csv": "Select prediction-statistics CSV path",
        "csv_files": "CSV files (*.csv)",
        "csv_exported": "Exported CSV: {path}",
        "csv_export_error": "CSV export error",
        "manual_statistics_setup": "Manual ground-truth statistics",
        "manual_statistics_description": (
            "Analyze only manually created or corrected labels. For model-prediction statistics, use Model use → Prediction statistics."
        ),
        "project_overview": "Project overview",
        "saved_projects": "Saved projects",
        "project_name": "Project name",
        "new_project": "New project",
        "load_project": "Open selected project",
        "delete_project": "Delete selected project",
        "delete_project_confirmation": (
            'Delete the saved settings for project "{name}"?\nImages, labels, models, and all other files in its directories will not be deleted.'
        ),
        "project_deleted": "Deleted project settings: {name}",
        "project_delete_error": "Project deletion error",
        "deleted_project_still_open": "The saved settings were deleted. The currently open images and labels remain available.",
        "save_project": "Save project",
        "edit_classes": "Edit classes…",
        "class_summary": "Class definitions",
        "no_saved_projects": "There are no saved projects",
        "project_saved": "Saved project: {name}",
        "project_save_error": "Project save error",
        "project_settings_error": "Project settings error",
        "project_loaded": "Opened project: {name}",
        "add_class": "Add class",
        "remove_class": "Remove selected class",
        "select_color": "Select class color",
        "class_id": "ID",
        "class_value": "Value",
        "class_weight": "Weight",
        "ignore_class": "Ignore",
        "class_color": "Color",
        "image_folder": "Image folder",
        "label_folder": "Label folder",
        "class_count": "Classes",
        "model_count": "Trained models",
        "open_or_change_project": "Open or change project",
        "training_setup": "Training setup",
        "training_model": "Model",
        "model_details": "Model architecture",
        "open_model_details": "Advanced settings…",
        "training_details": "Advanced training settings",
        "training_resource_estimate": "Estimate compute resources",
        "resource_ui_available": (
            "Within estimated capacity"
        ),
        "resource_ui_tight": (
            "Limited headroom"
        ),
        "resource_ui_insufficient": (
            "Likely insufficient capacity"
        ),
        "resource_ui_unknown": (
            "Available capacity could not be checked"
        ),
        "resource_ui_ram": (
            "RAM (system memory)"
        ),
        "resource_ui_gpu": (
            "GPU memory ({device})"
        ),
        "resource_ui_required": (
            "Estimated additional demand"
        ),
        "resource_ui_free": (
            "Currently available"
        ),
        "resource_ui_shortfall": (
            "Shortfall"
        ),
        "resource_ui_remaining": (
            "Estimated remaining capacity"
        ),
        "resource_ui_ratio": (
            "Estimated demand / currently available capacity: {percent}%"
        ),
        "resource_ui_no_reading": (
            "Available capacity could not be read; no percentage is shown."
        ),
        "resource_ui_zero_free": (
            "Available capacity is zero; a percentage cannot be calculated."
        ),
        "resource_ui_settings": (
            "{model} / {count} images / Input {width} × {height} / Batch {batch}"
        ),
        "resource_ui_disclaimer": (
            "This is an estimate. Actual usage varies; successful training is not guaranteed."
        ),
        "resource_ui_advice": (
            "Settings to review"
        ),
        "resource_ui_ram_advice": (
            "RAM: consider fewer or smaller images, or close other applications."
        ),
        "resource_ui_gpu_advice": (
            "GPU: reduce batch size, crop to smaller images, or reduce model channels or depth."
        ),
        "resource_ui_unknown_advice": (
            "Some capacity readings are unavailable. Check resource usage and estimate again."
        ),
        "resource_ui_details": (
            "Details and assumptions"
        ),
        "resource_ui_parameters": (
            "Parameter count"
        ),
        "resource_ui_weights": (
            "Model weights"
        ),
        "resource_ui_optimizer": (
            "Optimizer state"
        ),
        "resource_ui_activations": (
            "Intermediate data (per GPU or CPU)"
        ),
        "resource_ui_dataset": (
            "All decoded images and labels"
        ),
        "resource_ui_total": (
            "{name} total capacity"
        ),
        "resource_ui_not_sum": (
            "These components do not sum directly to estimated demand, which also includes gradients, temporary storage and headroom."
        ),
        "resource_ui_back": (
            "Back to settings"
        ),
        "resource_ui_start": (
            "Start with these settings"
        ),
        "resource_ui_close": (
            "Close"
        ),
        "resource_available": "Within estimated capacity",
        "resource_tight": "Limited headroom",
        "resource_insufficient": "Likely insufficient memory",
        "resource_unknown": "Unavailable",
        "training_resource_summary": (
            "{model} / {count} labeled images / Input {width} × {height} / Batch {batch}\n"
            "Parameters: {parameters}\nStatus: {status}"
        ),
        "training_resource_memory": "{name}: estimated additional {required} / currently available {available} / total {total}\n{status}",
        "training_resource_breakdown": (
            "Before margins: weights {weights} / optimizer state {optimizer} / saved activations per GPU or CPU {activations} / "
            "all decoded images and labels {dataset}"
        ),
        "training_resource_note": (
            "Additional RAM/VRAM estimates use FP32, backward and temporary storage, 25% headroom and fixed runtime overhead. "
            "CUDA mixed-precision savings are not assumed. Actual usage varies with preprocessing and other applications; "
            "success is not guaranteed. Duration and disk space are not estimated. Estimates are refreshed when starting training."
        ),
        "training_resource_advice": (
            "If capacity is insufficient, reduce batch size, crop to smaller images, reduce model channels/depth, or close other applications."
        ),
        "training_resource_continue": "Memory may be insufficient, or some capacity readings are unavailable. Start training with these settings?",
        "oversampling_settings": "Target-object oversampling",
        "oversampling_enabled": "Enable",
        "oversampling_strategy": "Sampling strategy",
        "oversampling_strategy_balanced": "Class-balanced mixture",
        "oversampling_strategy_ratio": "Object ratio (legacy)",
        "oversampling_target_classes": "Target classes",
        "oversampling_saturation_ratio": "Object ratio at maximum weight",
        "oversampling_maximum_multiplier": "Maximum sampling multiplier",
        "oversampling_baseline_share": "Baseline sampling share",
        "oversampling_minimum_pixels": "Minimum target pixels",
        "oversampling_target_required": "Select at least one target class when oversampling is enabled.",
        "training_preprocessing": "Image preprocessing",
        "edit_preprocessing": "Edit and preview…",
        "preprocessing_settings": "Image preprocessing pipeline",
        "preprocessing_description": (
            "These deterministic operations are shared by training, validation, and inference. "
            "They run from top to bottom; clear a check box to disable a step without deleting its settings."
        ),
        "add_preprocessing": "Add",
        "remove_preprocessing": "Remove",
        "move_up": "Move up",
        "move_down": "Move down",
        "restore_recommended_preprocessing": "Restore recommended settings",
        "preprocessing_options": "Selected operation settings",
        "preprocessing_original": "Before",
        "preprocessing_result": "After",
        "preprocessing_normalization_note": (
            "Data augmentation is configured separately. Channel mean and standard deviation are calculated "
            "from images after this preprocessing pipeline."
        ),
        "preprocessing_preview_unavailable": "No project image is available for preview.",
        "preprocessing_none": "None",
        "preprocessing_updated": "Image preprocessing settings updated.",
        "model_input_size_summary": "Input size: {width} × {height}",
        "model_input_size_unavailable": "Input size: not recorded",
        "model_preprocessing_summary": "Inference preprocessing: {pipeline}",
        "preprocessing_metadata_warning_title": "Preprocessing metadata warning",
        "preprocessing_metadata_missing": (
            "This checkpoint does not contain preprocessing metadata. "
            "Inference will use no preprocessing instead of guessing the training settings."
        ),
        "preprocessing_clahe": "CLAHE (Lab L channel)",
        "preprocessing_gamma": "Gamma correction",
        "preprocessing_brightness_contrast": "Brightness and contrast",
        "preprocessing_gaussian_blur": "Gaussian blur",
        "preprocessing_median_blur": "Median blur",
        "preprocessing_unsharp_mask": "Unsharp mask",
        "preprocessing_illumination_correction": "Illumination correction",
        "preprocessing_gray_world_white_balance": "Gray-World white balance",
        "preprocessing_option_clip_limit": "Clip limit",
        "preprocessing_option_tile_grid_size": "Tile grid size",
        "preprocessing_option_gamma": "Gamma",
        "preprocessing_option_contrast": "Contrast",
        "preprocessing_option_brightness": "Brightness",
        "preprocessing_option_kernel_size": "Kernel size",
        "preprocessing_option_sigma": "Sigma",
        "preprocessing_option_amount": "Amount",
        "tooltip_preprocessing_clahe": "Converts BGR to Lab and enhances local contrast only in the L (luminance) channel, preserving chroma.",
        "tooltip_preprocessing_gamma": "Adjusts midtone brightness nonlinearly. A value of 1.0 makes no change.",
        "tooltip_preprocessing_brightness_contrast": "Multiplies pixel values by contrast, then adds the brightness offset.",
        "tooltip_preprocessing_gaussian_blur": "Applies Gaussian smoothing to reduce high-frequency noise.",
        "tooltip_preprocessing_median_blur": "Uses the neighborhood median to suppress impulse noise.",
        "tooltip_preprocessing_unsharp_mask": "Adds high-frequency detail derived from a blurred image to sharpen edges.",
        "tooltip_preprocessing_illumination_correction": (
            "Removes low-frequency background luminance from the Lab L channel to reduce uneven lighting."
        ),
        "tooltip_preprocessing_gray_world_white_balance": "Scales color channels so that their image-wide means are equal.",
        "tooltip_preprocessing_option_clip_limit": "Limits local contrast amplification in CLAHE.",
        "tooltip_preprocessing_option_tile_grid_size": "Number of tiles along each image dimension.",
        "tooltip_preprocessing_option_gamma": "Values below 1 darken the image; values above 1 brighten it.",
        "tooltip_preprocessing_option_contrast": "Pixel-value multiplier relative to the neutral value of 1.0.",
        "tooltip_preprocessing_option_brightness": "Offset added to pixel values, from -255 to 255.",
        "tooltip_preprocessing_option_kernel_size": "Odd neighborhood size. An even value is advanced to the next odd value during processing.",
        "tooltip_preprocessing_option_sigma": "Standard deviation of the Gaussian; larger values affect a wider area.",
        "tooltip_preprocessing_option_amount": "Strength of the high-frequency component added to the source image.",
        "runtime_settings": "Runtime settings",
        "optimization_settings": "Optimization settings",
        "compute_device": "Compute device",
        "cpu": "CPU",
        "gpu": "GPU (CUDA)",
        "selected_gpus": "GPUs to use (multiple selection allowed)",
        "optimizer": "Optimizer",
        "learning_rate": "Learning rate",
        "weight_decay": "Weight decay",
        "momentum": "Momentum",
        "scheduler": "Scheduler",
        "scheduler_none": "None",
        "scheduler_step": "Decay interval (epochs)",
        "scheduler_gamma": "Decay rate",
        "scheduler_tmax": "Cycle length (epochs)",
        "early_stopping": "Enable early stopping",
        "early_stop_patience": "Early-stopping patience",
        "early_stop_delta": "Minimum improvement",
        "checkpoint_settings": "Checkpoint selection",
        "checkpoint_save_policy": "Save policy",
        "checkpoint_best_only": "Save only when the monitor improves",
        "checkpoint_every_epoch": "Save every epoch",
        "checkpoint_monitor": "Selection monitor",
        "checkpoint_target_class": "Target class",
        "monitor_mean_iou": "Mean IoU",
        "monitor_macro_f1": "Macro F1",
        "monitor_pixel_accuracy": "Pixel Accuracy",
        "monitor_validation_loss": "Validation Loss",
        "monitor_class_iou": "Selected-class IoU",
        "monitor_class_f1": "Selected-class F1",
        "training_progress": "Training progress",
        "loss": "Loss",
        "percent": "Metric value (%)",
        "validation_metrics": "Validation metrics",
        "aggregate_metrics": "Aggregate metrics",
        "class_metrics": "Per-class metrics",
        "recommended_checkpoint_none": "Recommended checkpoint: not available yet",
        "recommended_checkpoint": "Recommended checkpoint: {path} — {metric} {score} (epoch {epoch})",
        "training_method": "Training method",
        "training_mode_new": "New training",
        "training_mode_new_description": "Train a new model from the active project and current settings.",
        "training_mode_exact_resume": "Resume training exactly",
        "training_mode_exact_resume_description": "Continue with identical data and fixed settings, including optimizer runtime state.",
        "training_mode_warm_start": "Additional training from a model",
        "training_mode_warm_start_description": (
            "Use only model weights as initialization and start a new run with current data and editable settings."
        ),
        "training_checkpoint_source": "Source checkpoint",
        "training_checkpoint_information": "Checkpoint information",
        "training_checkpoint_not_selected": "Select a checkpoint.",
        "training_checkpoint_summary": (
            "Model: {model}\nCompleted epoch: {epoch}\nMonitor: {monitor} / {score}\n"
            "Optimizer: {optimizer}\nScheduler: {scheduler}\nPreprocessing: {preprocessing}\nClasses: {classes}"
        ),
        "training_checkpoint_exact_available": "This checkpoint can resume exactly. Data content is verified when training starts.",
        "training_checkpoint_warm_available": "This checkpoint can initialize an additional training run.",
        "training_checkpoint_incompatible": "This checkpoint cannot be used: {reason}",
        "training_checkpoint_reason_runtime_state_missing": "exact-continuation runtime state is missing",
        "training_checkpoint_reason_training_result_missing": "no completed epoch is recorded",
        "training_checkpoint_reason_unsupported_state_version": "the runtime-state format is unsupported",
        "training_checkpoint_reason_early_stopping": "the run already reached early stopping",
        "training_checkpoint_reason_task": "it is not a semantic-segmentation checkpoint",
        "training_checkpoint_reason_model": "the model architecture is unsupported",
        "training_checkpoint_reason_classes": "ordered active class values differ from the current project",
        "training_checkpoint_reason_input": "input metadata or the dataset fingerprint is missing",
        "switch_to_warm_start": "Switch to additional training from this model",
        "additional_epochs": "Additional epochs",
        "training_epoch_projection": "Completed {completed} + additional {additional} = planned final epoch {total}",
        "training_output_directory": "Output directory",
        "start_new_training": "Start new training",
        "start_exact_resume": "Resume training from epoch {epoch}",
        "start_warm_training": "Start additional training from this model",
        "resume_checkpoint_none": "Latest continuation state: not available yet",
        "resume_checkpoint": "Latest continuation state: {path} (epoch {epoch})",
        "continue_latest_training": "Continue from latest state",
        "training_output_not_empty": "Select an empty or non-existent output directory.",
        "training_checkpoint_load_error": "Training checkpoint load error",
        "training_resume_anchor_log": "Added checkpoint values at epoch {epoch} as the progress connection point.",
        "training_resume_runtime_warning": "Continuation-state adaptation: {warning}",
        "training_resume_warning_amp_device_adapted": "The AMP scaler was initialized for the changed compute device.",
        "training_resume_warning_cuda_rng_gpu_count_adapted": "CUDA random states were adapted to the selected GPU count.",
        "training_resume_warning_cuda_rng_cpu": "CUDA random states were not restored because training uses the CPU.",
        "training_resume_warning_dataloader_count_adapted": "Random states were adapted to the current data-loader count.",
        "training_exact_data_mismatch": (
            "Images, labels, classes, preprocessing, or split conditions differ from the source. "
            "Select additional training from the existing model instead of exact resume."
        ),
        "select_gpu": "Select at least one GPU when GPU (CUDA) is selected.",
        "training_settings_updated": "Updated training details for {model}.",
        "training_started_log": "Started {model} with {count} labeled images. Progress CSV: {csv}",
        "training_stop_requested": "Requested training stop.",
        "training_finished_log": "Training finished. Progress CSV: {csv}",
        "mid_layers": "Middle layers",
        "mid_stride": "Middle-layer stride",
        "model_image_size": "Input image size",
        "unet_base_channels": "U-Net base channels",
        "unet_depth": "U-Net depth",
        "model_backbone": "Backbone",
        "pretrained_backbone": "Use pretrained weights",
        "context_module": "Multi-scale context module",
        "normalization": "Normalization",
        "normalization_none": "No normalization",
        "normalization_group": "Group normalization",
        "normalization_instance": "Instance normalization",
        "normalization_batch": "Batch normalization",
        "activation": "Activation function",
        "tooltip_model_backbone": (
            "Feature extractor used by DeepLabV3+. Xception preserves the existing architecture; ResNet can use pretrained weights."
        ),
        "tooltip_pretrained_backbone": (
            "Initialize ResNet from ImageNet-pretrained weights. The weights may need to be downloaded on first use."
        ),
        "tooltip_context_module": (
            "ASPP uses independent convolutions for each dilation rate. KSASPP shares one separable convolution "
            "to reduce parameters. Compare accuracy and root-length error before selecting it."
        ),
        "tooltip_mid_layers": "Number of Xception middle-flow blocks. Higher values increase capacity and computation. The recommended value is 16.",
        "tooltip_mid_stride": (
            "DeepLabV3+ output stride. A smaller value preserves more detail but uses more GPU memory. The recommended value is 16."
        ),
        "tooltip_model_image_size": (
            "Side length of the square image passed to ViT. Larger values preserve detail but increase computation and memory use."
        ),
        "tooltip_unet_base_channels": (
            "Feature channels in the first U-Net level. Larger values increase capacity and GPU memory use. The standard value is 64."
        ),
        "tooltip_unet_depth": (
            "Number of U-Net downsampling levels. The standard value is 4; deeper models increase receptive field and computation."
        ),
        "tooltip_normalization": (
            "Feature normalization method. Group normalization is recommended because it remains stable with small batches."
        ),
        "tooltip_activation": "Activation function used by convolution blocks. ReLU is recommended for most training runs.",
        "tooltip_batch_size": "Images processed per parameter update. Larger batches use more GPU memory. The recommended initial value is 4.",
        "tooltip_compute_device": "Choose whether training runs on the CPU or CUDA-capable GPUs.",
        "tooltip_selected_gpus": (
            "Select GPUs used for training. Multiple selections use DataParallel, with the first GPU acting as the primary device."
        ),
        "tooltip_optimizer": "Algorithm used to update model weights. AdamW is the recommended general-purpose default.",
        "tooltip_learning_rate": "Size of each weight update. Values that are too high can be unstable; values that are too low converge slowly.",
        "tooltip_weight_decay": "Strength of weight regularization used to reduce overfitting.",
        "tooltip_momentum": "How strongly SGD carries forward previous update directions. The recommended value is 0.9.",
        "tooltip_scheduler": "Method used to adjust the learning rate during training. Select None when no schedule is required.",
        "tooltip_scheduler_step": "Number of epochs between StepLR learning-rate reductions.",
        "tooltip_scheduler_gamma": "Multiplier applied by StepLR. A value of 0.1 reduces the learning rate to one tenth.",
        "tooltip_scheduler_tmax": "Number of epochs for CosineAnnealingLR to reach its minimum learning rate.",
        "tooltip_early_stopping": "Automatically stop training when the selected monitor has not improved for the configured period.",
        "tooltip_early_stop_patience": "Maximum number of epochs to wait for improvement in the selected monitor.",
        "tooltip_early_stop_delta": (
            "Only changes larger than this value count as improvement: a decrease for loss and an increase for other metrics."
        ),
        "tooltip_checkpoint_save_policy": "Choose whether to save every epoch or only epochs that improve the selected monitor.",
        "tooltip_checkpoint_monitor": "Validation metric used to recommend checkpoints and drive early stopping.",
        "tooltip_checkpoint_target_class": "Class monitored when selected-class IoU or F1 is used.",
        "model_structure_output": "Model structure output",
        "view_model_structure": "View model structure",
        "export_advanced_model_structure": "Export advanced formats…",
        "model_structure_view": "Model structure",
        "model_structure_summary": (
            "Model: {model} ({implementation})\nInput image: {width} × {height} px　Output classes: {classes}\n"
            "Total parameters: {total}　Trainable: {trainable}"
        ),
        "model_architecture_summary": "Architecture settings: {settings}",
        "recommended_defaults": "Recommended defaults",
        "model_structure_tree_help": ("A model consists of processing blocks. Expand an item to inspect the layers contained in each block."),
        "model_block": "Block / layer",
        "layer_type": "Type",
        "direct_parameters": "Direct parameters",
        "subtree_parameters": "Parameters including children",
        "expand_all": "Expand all",
        "collapse_all": "Collapse all",
        "model_structure_error": "Model structure display error",
        "export_onnx": "ONNX format",
        "export_tfevent": "TensorBoard tfevent format",
        "export_model_structure": "Export model structure…",
        "select_export_directory": "Select model output directory",
        "select_output_format": "Select at least one output format.",
        "model_exported": "Exported model structure: {path}",
        "model_exported_log": "Exported model structure: {path}",
        "model_export_error": "Model export error",
        "epochs": "Epochs",
        "batch_size": "Batch size",
        "start_training": "Start training",
        "stop_training": "Stop training",
        "training_execution": "Training execution",
        "training_status": "Training status",
        "training_idle": "Idle",
        "training_running": "Training is running",
        "training_completed": "Training completed",
        "training_requires_labels": "Training requires at least two labeled images.",
        "training_started": "Model training started",
        "training_error": "Training error",
        "inference_setup": "Inference setup",
        "loaded_model": "Loaded model",
        "no_model_loaded": "No model loaded",
        "prediction_scope": "Images to process",
        "current_image_only": "Current image",
        "unlabeled_images": "Unlabeled images",
        "all_images": "All images",
        "run_preview": "Run preview",
        "apply_preview": "Apply preview to labels",
        "preview_ready": "Created inference previews for {count} images",
        "no_preview": "There are no inference previews to apply.",
        "apply_preview_confirmation": "Save inference results for {count} images as labels?",
        "inference_applied": "Saved inference results for {count} images",
        "analysis_setup": "Analysis setup",
        "run_analysis": "Run analysis",
        "analysis_empty": "There are no labels to analyze.",
        "analysis_complete": "Analyzed {count} labels",
        "class_name": "Class",
        "labeled_pixels": "Labeled pixels",
        "area_ratio": "Area ratio (%)",
        "images_present": "Images present",
        "register_script": "Register Python script…",
        "no_registered_scripts": "No registered scripts",
        "select_script": "Select Python script",
        "python_scripts": "Python scripts (*.py)",
        "script_registered": "Registered script: {name}",
        "script_registration_error": "Script registration error",
        "run_script": "Run script",
        "run_script_confirmation": 'Run "{name}"? Registered scripts can perform arbitrary actions on this computer. Run only scripts you trust.',
        "script_running": "Running script: {name}",
        "script_failed": "Script execution failed",
        "script_finished": "Script finished: {name}",
        "script_mask_applied": "Applied the script output mask",
        "script_error": "Script error",
        "project": "Project",
        "status": "Status",
        "current_image": "Current image",
        "tool_settings": "Tool settings",
        "brush_radius": "Brush radius",
        "color_tolerance": "Color tolerance",
        "show_mask_overlay": "Show mask overlay",
        "overlay_opacity": "Overlay opacity",
        "classes": "Classes",
        "images": "Images",
        "show_thumbnails": "Show thumbnails",
        "no_project": "No project loaded",
        "open_project": "Open project",
        "save": "Save",
        "undo": "Undo",
        "redo": "Redo",
        "previous_image": "Previous image",
        "next_image": "Next image",
        "copy_previous": "Copy previous mask",
        "reload_classes": "Reload class definitions",
        "load_model": "Load trained model",
        "run_inference": "Infer current image",
        "tools": "Tools",
        "semi_automatic": "Semi-automatic assistance",
        "model_assistance": "Model inference assistance",
        "brush": "Brush (B)",
        "eraser": "Eraser (E)",
        "flood_fill": "Flood fill (F)",
        "smart_select": "Similar color selection (S)",
        "select_grabcut": "GrabCut (G)",
        "select_image_folder": "Select image folder",
        "select_label_folder": "Select label output folder",
        "select_class_file": "Select class definition JSON",
        "select_model_file": "Select trained model",
        "checkpoint_files": "Training checkpoints (*.zip)",
        "json_files": "JSON (*.json)",
        "load_error": "Load error",
        "model_error": "Model error",
        "inference_error": "Inference error",
        "no_images": "No images were found",
        "progress": "{labeled}/{total} images labeled",
        "image_position": "{current}/{total}: {name}",
        "saved": "Saved: {name}",
        "copy": "Copy",
        "no_previous_mask": "No mask is available from the previous image. Save one image first.",
        "copied_previous_mask": "Copied the previous image mask",
        "class_definition": "Class definitions",
        "no_class_file": "No class definition file is configured.",
        "classes_reloaded": "Reloaded class definitions",
        "unsaved_changes": "Unsaved changes",
        "discard_changes": "There are unsaved changes. Discard them and continue?",
        "model_loaded": "Loaded model: {name}",
        "model_not_loaded": "Load a trained model first.",
        "checkpoint_required": "Model evaluation requires a training checkpoint (.zip) containing model metadata.",
        "checkpoint_task_mismatch": "The checkpoint task is not semantic segmentation: {task}",
        "inference_complete": "Applied the model prediction to the mask",
        "model_class_mismatch": "The model class values {model_values} do not match the project class values {project_values}.",
        "applied_flood_fill": "Applied flood fill",
        "applied_smart_select": "Applied similar color selection",
        "applied_grabcut": "Applied GrabCut",
    },
}


def set_language(language: Language) -> None:
    """Set the language used by :func:`tr`.

    Parameters
    ----------
    language:
        Supported language identifier, currently ``"ja"`` or ``"en"``.

    Raises
    ------
    ValueError
        If ``language`` is unsupported.
    """
    if language not in _MESSAGES:
        raise ValueError(f"Unsupported language: {language}")
    global _language
    _language = language


def current_language() -> Language:
    """Return the active UI language.

    Returns
    -------
    str
        Current language identifier.
    """
    return _language


def tr(key: str, **values: object) -> str:
    """Translate a UI message and substitute named values.

    Parameters
    ----------
    key:
        Message-catalog key.
    **values:
        Named replacement values used by ``str.format_map``.

    Returns
    -------
    str
        Localized and formatted message.
    """
    text = _MESSAGES[_language].get(key, key)
    return text.format_map(_FormatValues(values))


class _FormatValues(dict[str, object]):
    """Leave missing placeholders visible while formatting diagnostic messages."""

    def __missing__(self, key: str) -> str:
        """Preserve an unresolved format placeholder.

        Parameters
        ----------
        key:
            Missing placeholder name.

        Returns
        -------
        str
            Placeholder text in braces.
        """
        return "{" + key + "}"
