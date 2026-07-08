import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main as stock_main


def test_launch_batch_report_in_background_uses_batch_flag_and_project_root():
    with patch.object(stock_main.subprocess, "Popen") as mock_popen:
        stock_main.launch_batch_report_in_background()

    args, kwargs = mock_popen.call_args
    assert args[0][-1] == "--batch"
    assert Path(args[0][1]).name == "main.py"
    assert Path(kwargs["cwd"]).name == "StockPrediction"


def test_main_starts_batch_and_dashboard_when_email_on_start_enabled():
    with patch.object(stock_main, "launch_batch_report_in_background") as mock_batch, \
         patch.object(stock_main, "launch_dashboard", return_value=0) as mock_dashboard:
        result = stock_main.main(["--email-on-start", "--port", "8503"])

    assert result == 0
    mock_batch.assert_called_once_with()
    mock_dashboard.assert_called_once_with(port=8503)


def test_main_skips_batch_job_for_normal_dashboard_launch():
    with patch.object(stock_main, "launch_batch_report_in_background") as mock_batch, \
         patch.object(stock_main, "launch_dashboard", return_value=0) as mock_dashboard:
        result = stock_main.main([])

    assert result == 0
    mock_batch.assert_not_called()
    mock_dashboard.assert_called_once_with(port=None)
