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


def test_result_page_defaults_to_none_and_round_trips():
    r = describe.Result(text="x", backend="local", model="m", latency_s=0.1)
    assert r.page is None
    r2 = describe.Result(text="x", backend="local", model="m", latency_s=0.1, page=3)
    assert r2.page == 3


def test_has_meaningful_text():
    assert not describe._has_meaningful_text("")
    assert not describe._has_meaningful_text("   \n\t  ")
    assert not describe._has_meaningful_text("short")
    assert describe._has_meaningful_text("This is a real paragraph of extracted document text.")


def test_split_pdftotext_output_multi_page():
    pages = describe._split_pdftotext_output("page one\fpage two\fpage three", expected_page_count=3)
    assert pages == ["page one", "page two", "page three"]


def test_split_pdftotext_output_single_page_no_form_feed():
    pages = describe._split_pdftotext_output("only page", expected_page_count=1)
    assert pages == ["only page"]


def test_split_pdftotext_output_drops_trailing_empty_segment():
    # pdftotext trails with a form feed after the last page in some versions
    pages = describe._split_pdftotext_output("page one\fpage two\f", expected_page_count=2)
    assert pages == ["page one", "page two"]


def test_split_pdftotext_output_returns_none_on_mismatch():
    assert describe._split_pdftotext_output("page one\fpage two", expected_page_count=5) is None
