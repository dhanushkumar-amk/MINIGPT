"""Thermal guard stops safely when temperature or telemetry is unsafe."""
from unittest.mock import patch

import pytest

from training.thermal import ThermalGuard


def test_limit_and_cooldown(tmp_path):
    guard=ThermalGuard(log_path=tmp_path/'thermal.jsonl',batch_delay_seconds=0)
    with patch.object(guard,'read',side_effect=[64.,58.,51.]),patch('training.thermal.time.sleep'):
        guard.check()
    with patch.object(guard,'read',return_value=73.):
        with pytest.raises(RuntimeError,match='stop temperature'):guard.check()


def test_telemetry_errors_are_not_ignored(tmp_path):
    guard=ThermalGuard(log_path=tmp_path/'thermal.jsonl',batch_delay_seconds=0)
    with patch.object(guard,'read',side_effect=TimeoutError):
        with pytest.raises(TimeoutError):guard.check()


def test_invalid_thresholds(tmp_path):
    with pytest.raises(ValueError):ThermalGuard(pause_c=50,resume_c=60,log_path=tmp_path/'log')
