"""Unit tests for CollectorClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from collector.client import CollectorAuthError, CollectorClient, CollectorFetchError


def _make_response(status_code: int, json_body: dict | None = None, text: str = "") -> MagicMock:
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.text = text
    response.is_success = 200 <= status_code < 300
    response.json.return_value = json_body or {}
    return response


class TestCollectorClient:
    def setup_method(self):
        self.client = CollectorClient(source="test_source")

    def test_fetch_success(self):
        """mock returns 200 with JSON body"""
        mock_response = _make_response(200, json_body={"price": 42.0})

        with patch("httpx.Client") as mock_client_cls:
            mock_ctx = MagicMock()
            mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
            mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.get.return_value = mock_response

            with patch("time.sleep"):
                result = self.client.fetch("http://example.com/data")

        assert result == {"price": 42.0}
        mock_ctx.get.assert_called_once_with("http://example.com/data", params=None)

    def test_fetch_retries_on_failure_then_raises(self):
        """mock always raises httpx.RequestError, assert CollectorFetchError raised after 3 retries"""
        with patch("httpx.Client") as mock_client_cls:
            mock_ctx = MagicMock()
            mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
            mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.get.side_effect = httpx.RequestError("connection failed")

            with patch("time.sleep"):
                with pytest.raises(CollectorFetchError) as exc_info:
                    self.client.fetch("http://example.com/data")

        assert mock_ctx.get.call_count == 3
        assert exc_info.value.error.retries == 3
        assert exc_info.value.error.source == "test_source"

    def test_fetch_auth_error_no_retry(self):
        """mock returns 401, assert CollectorAuthError raised with 0 retries"""
        mock_response = _make_response(401, text="unauthorized")

        with patch("httpx.Client") as mock_client_cls:
            mock_ctx = MagicMock()
            mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
            mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.get.return_value = mock_response

            with patch("time.sleep") as mock_sleep:
                with pytest.raises(CollectorAuthError) as exc_info:
                    self.client.fetch("http://example.com/data")

        mock_ctx.get.assert_called_once()
        mock_sleep.assert_not_called()
        assert exc_info.value.error.retries == 0

    def test_fetch_retry_delays(self):
        """mock fails twice then succeeds, assert result returned (no exception)"""
        success_response = _make_response(200, json_body={"ok": True})

        with patch("httpx.Client") as mock_client_cls:
            mock_ctx = MagicMock()
            mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
            mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.get.side_effect = [
                httpx.RequestError("fail 1"),
                httpx.RequestError("fail 2"),
                success_response,
            ]

            with patch("time.sleep") as mock_sleep:
                result = self.client.fetch("http://example.com/data")

        assert result == {"ok": True}
        assert mock_ctx.get.call_count == 3
        assert mock_sleep.call_count == 2
