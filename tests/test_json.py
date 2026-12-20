import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import pytest

from rootstats.ml.container.meta import InputOptions, InputSetting
from rootstats.utils.json import from_dict, from_file, from_str, to_dict, to_file, to_str


class UserStatus(StrEnum):
    ACTIVE = "active"
    INACTIVE = "inactive"


@dataclass
class Profile:
    city: str
    zip_code: int


@dataclass
class User:
    user_id: int
    name: str
    active: bool
    created_at: datetime
    status: UserStatus
    profile: Profile
    tags: list[str]
    points: tuple[int, ...]
    options: dict[str, int]
    nickname: str | None = None


def _sample_user() -> User:
    return User(
        user_id=10,
        name="alice",
        active=True,
        created_at=datetime(2026, 1, 2, 3, 4, 5),
        status=UserStatus.ACTIVE,
        profile=Profile(city="tokyo", zip_code=1000001),
        tags=["ml", "cv"],
        points=(1, 2, 3),
        options={"retry": 3, "timeout": 10},
        nickname=None,
    )


def test_to_dict_encodes_nested_dataclass_and_enum():
    encoded = to_dict(_sample_user())

    assert encoded["user_id"] == 10
    assert encoded["status"] == "active"
    assert encoded["profile"] == {"city": "tokyo", "zip_code": 1000001}
    assert encoded["tags"] == ["ml", "cv"]
    assert encoded["points"] == (1, 2, 3)
    assert encoded["options"] == {"retry": 3, "timeout": 10}
    assert encoded["nickname"] is None


def test_from_dict_decodes_nested_dataclass_datetime_and_optional():
    src = {
        "user_id": 7,
        "name": "bob",
        "active": False,
        "created_at": "2026-02-03 04:05:06",
        "status": "inactive",
        "profile": {"city": "osaka", "zip_code": 5400001},
        "tags": ["a", "b"],
        "points": [9, 8, 7],
        "options": {"retry": 1},
    }

    decoded = from_dict(User, src)

    assert decoded.user_id == 7
    assert decoded.status is UserStatus.INACTIVE
    assert decoded.profile == Profile(city="osaka", zip_code=5400001)
    assert decoded.points == (9, 8, 7)
    assert decoded.nickname is None
    assert decoded.created_at == datetime(2026, 2, 3, 4, 5, 6)


def test_from_str_and_to_str_roundtrip():
    original = _sample_user()

    json_str = to_str(original)
    decoded = from_str(User, json_str)

    assert decoded == original


def test_from_file_uses_test_data_file():
    src_path = Path(__file__).parent / "data" / "user.json"
    loaded = from_file(User, src_path)

    assert loaded.user_id == 20
    assert loaded.name == "charlie"
    assert loaded.profile.city == "nagoya"
    assert loaded.status is UserStatus.ACTIVE
    assert loaded.nickname == "chaz"


def test_to_file_writes_valid_json(tmp_path: Path):
    dst = tmp_path / "out.json"
    to_file(_sample_user(), dst)

    with open(dst, "r", encoding="utf-8") as f:
        parsed = json.load(f)

    assert parsed["name"] == "alice"
    assert parsed["profile"]["city"] == "tokyo"
    assert parsed["status"] == "active"


def test_from_dict_raises_for_missing_required_key():
    src = {
        "user_id": 1,
        "name": "x",
        "active": True,
        "created_at": "2026-01-01 00:00:00",
        "status": "active",
        "profile": {"city": "tokyo", "zip_code": 1000001},
        "tags": [],
        "points": [],
        # options is missing
    }

    with pytest.raises(KeyError):
        from_dict(User, src)


def test_from_dict_raises_for_invalid_primitive_value():
    src = {
        "user_id": "not-an-int",
        "name": "x",
        "active": True,
        "created_at": "2026-01-01 00:00:00",
        "status": "active",
        "profile": {"city": "tokyo", "zip_code": 1000001},
        "tags": [],
        "points": [],
        "options": {},
    }

    with pytest.raises(TypeError):
        from_dict(User, src)


def test_input_setting_without_preprocessing_uses_default():
    decoded = from_dict(InputSetting, {"batch_size": 4})

    assert decoded.batch_size == 4
    assert decoded.preprocessing is None


def test_input_options_apply_defaults_for_new_split_metadata():
    decoded = from_dict(
        InputOptions,
        {
            "num_loader_workers": 0,
            "use_cache": False,
            "cache_dir": None,
        },
    )

    assert decoded.split_seed == 42
    assert decoded.validation_ratio == 0.2
    assert decoded.oversampling.enabled is False
    assert decoded.oversampling.target_class_values == []
    assert decoded.oversampling.strategy == "ratio"
    assert decoded.oversampling.baseline_share == 0.5
    assert decoded.oversampling.minimum_target_pixels == 1
