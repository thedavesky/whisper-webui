import pytest

from modules.whisper.data_classes import WhisperParams


@pytest.mark.parametrize("value,expected", [
    (0, [0.0]),
    ("0", [0.0]),
    ("0.2", [0.2]),
    ("[0, 0.5]", [0.0, 0.5]),
    ([0.2, 1], [0.2, 1.0]),
])
def test_temperature_parsing(value, expected):
    assert WhisperParams(temperature=value).temperature == expected


@pytest.mark.parametrize("value", ["-1", [0.0, -0.2], "[]", "abc", "[0, 'x']"])
def test_temperature_invalid(value):
    with pytest.raises(ValueError):
        WhisperParams(temperature=value)


def test_temperature_default_is_fallback_list():
    assert WhisperParams().temperature == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
