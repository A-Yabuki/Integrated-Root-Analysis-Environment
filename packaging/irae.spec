# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file specification for the IRAE Windows application."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata


PROJECT_ROOT = Path(SPECPATH).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"

datas = []
datas.append((str(PROJECT_ROOT / "resources"), "resources"))
for package_name in ("cvxpy", "matplotlib", "tensorboard", "onnxscript"):
    datas += collect_data_files(package_name)
for distribution_name in ("matplotlib", "numpy", "torch", "torchvision", "typeguard"):
    try:
        datas += copy_metadata(distribution_name)
    except Exception:
        pass

hiddenimports = [
    "aiofiles",
    "annotator.inference",
    "annotator.ui.crop_tool",
    "annotator.ui.registration_tool",
    "cv2",
    "cvxopt",
    "cvxpy",
    "exifread",
    "matplotlib",
    "numpy",
    "onnxscript",
    "pandas",
    "psutil",
    "PySide6",
    "rootstats.ml.modules.deeplabv3plus",
    "rootstats.ml.modules.unet",
    "rootstats.ml.modules.vit",
    "rootstats.ml.modules.xception",
    "rootstats.ui.widgets.splash",
    "skimage",
    "tensorboard",
    "torch",
    "torchvision",
    "tqdm",
    "typeguard",
]
hiddenimports += collect_submodules("tensorboard.plugins")

analysis = Analysis(
    [str(SOURCE_ROOT / "annotator" / "__main__.py")],
    pathex=[str(SOURCE_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["hypothesis", "pytest"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="IRAE",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
