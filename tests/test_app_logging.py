from annotator.app_logging import ApplicationLogger


def test_application_logger_writes_rootstats_managed_log(tmp_path) -> None:
    logger = ApplicationLogger(tmp_path)

    logger.info("test log entry")
    logger.stop()

    log_path = tmp_path / "logs" / "annotator.log"
    assert "test log entry" in log_path.read_text(encoding="utf-8")
