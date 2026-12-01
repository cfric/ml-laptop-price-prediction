import pytest

from src.storage import validate_storage_configuration


@pytest.mark.parametrize(
    ("storage_type", "total", "ssd", "hdd"),
    [
        ("SSD/Flash", 512.0, 512.0, 0.0),
        ("HDD/Hybrid", 1000.0, 0.0, 1000.0),
        ("SSD + HDD", 1256.0, 256.0, 1000.0),
    ],
)
def test_valid_storage_configurations(storage_type, total, ssd, hdd):
    validate_storage_configuration(storage_type, total, ssd, hdd)


@pytest.mark.parametrize(
    ("storage_type", "total", "ssd", "hdd"),
    [
        ("SSD/Flash", 512.0, 256.0, 256.0),
        ("HDD/Hybrid", 1000.0, 512.0, 488.0),
        ("SSD + HDD", 512.0, 512.0, 0.0),
        ("SSD/Flash", 512.0, 0.0, 0.0),
    ],
)
def test_invalid_storage_configurations(storage_type, total, ssd, hdd):
    with pytest.raises(ValueError):
        validate_storage_configuration(storage_type, total, ssd, hdd)
