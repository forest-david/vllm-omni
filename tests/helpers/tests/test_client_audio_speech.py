# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speech client request and streaming response tests."""

import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.helpers import assertions
from tests.helpers.client import OmniResponse, OnlineOmniClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_distinct_concurrent_speech_requests_validate_corresponding_transcripts(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)

    def create(**kwargs):
        barrier.wait()
        return kwargs["input"].encode()

    client = object.__new__(OnlineOmniClient)
    client.client = SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(create=create)))
    client.run_level = "advanced_model"
    client.log_stats = False
    monkeypatch.setattr(
        client,
        "_process_non_stream_audio_speech_response",
        lambda response, **kwargs: OmniResponse(success=True, audio_bytes=response, audio_format="audio/wav"),
    )
    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", lambda audio, **kwargs: audio.decode())
    texts = ["The train leaves tomorrow morning.", "Please put the notebook on the table."]
    responses = client.send_audio_speech_request(
        [
            {"model": "test-model", "input": text, "response_format": "wav", "transcript_expected_text": text}
            for text in texts
        ]
    )
    assert [response.audio_bytes for response in responses] == [text.encode() for text in texts]


@pytest.mark.parametrize(
    ("configs", "request_num", "message"),
    [
        ([], 1, "must not be empty"),
        ([{"model": "test-model", "input": "Hello"}], 2, "request_num is not supported"),
    ],
)
def test_speech_request_list_rejects_ambiguous_batches(configs, request_num, message):
    client = object.__new__(OnlineOmniClient)
    with pytest.raises(ValueError, match=message):
        client.send_audio_speech_request(configs, request_num=request_num)


_DELTA = {"type": "speech.audio.delta", "response_format": "pcm", "audio": "AQI="}
_ERROR = {"type": "speech.audio.error", "error": {"message": "synthesis failed", "code": 500}}
_DONE = {"type": "speech.audio.done"}


@pytest.mark.parametrize(
    ("events", "error"),
    [
        ([_DELTA, _DELTA, _DONE], None),
        ([_ERROR], "synthesis failed"),
        ([_DELTA, _ERROR], "synthesis failed"),
        ([_DELTA, _ERROR, _DONE], "synthesis failed"),
        ([_DELTA], "speech.audio.done"),
        ([_DONE], "no audio"),
    ],
)
def test_speech_sse_completion(events, error):
    client = object.__new__(OnlineOmniClient)
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    response = httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, text=body)
    result = client._process_stream_audio_speech_response(
        response, response_format="pcm", wall_start=time.perf_counter()
    )

    if error is None:
        assert result.success
        assert result.audio_format == "audio/pcm"
        assert result.audio_bytes == b"\x01\x02" * 2
    else:
        assert not result.success
        assert not result.audio_bytes
        with pytest.raises(AssertionError, match=error):
            assertions.assert_audio_speech_response(result, {"response_format": "pcm"}, "core_model")


def test_speech_stream_rejects_wrong_content_type():
    client = object.__new__(OnlineOmniClient)
    response = httpx.Response(200, headers={"content-type": "audio/pcm"}, content=b"\x01\x02")
    result = client._process_stream_audio_speech_response(
        response, response_format="wav", wall_start=time.perf_counter()
    )
    assert result.success
    with pytest.raises(AssertionError, match="audio/pcm"):
        assertions.assert_audio_speech_response(result, {"response_format": "wav"}, "core_model")
