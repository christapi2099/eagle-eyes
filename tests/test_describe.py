from pathlib import Path

import pytest

from eagle_eyes import describe


def test_is_low_content_flags_short_output():
    assert describe._is_low_content("")
    assert describe._is_low_content("ok")
    assert not describe._is_low_content("Eagle Eyes test 12345")


def test_is_low_content_flags_refusals():
    assert describe._is_low_content("I cannot see any image content here.")
    assert not describe._is_low_content("The image contains a blue circle on a white background.")


def test_is_credit_exhausted_on_402():
    assert describe._is_credit_exhausted(402, "")


def test_is_credit_exhausted_on_quota_body():
    assert describe._is_credit_exhausted(429, '{"error": "insufficient credits remaining"}')


def test_is_credit_exhausted_false_on_generic_error():
    assert not describe._is_credit_exhausted(500, '{"error": "internal server error"}')


def test_describe_raises_on_missing_file(tmp_path):
    missing = tmp_path / "does-not-exist.png"
    with pytest.raises(describe.DescribeError):
        describe.describe(missing)


def test_build_payload_shape(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    data_url = describe._encode_image(img)
    payload = describe._build_payload("m", data_url, "prompt text")
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "prompt text"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == data_url
