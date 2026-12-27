import pydantic
import pytest

import dspy
from dspy.adapters.types.audio import _normalize_audio_format


def test_audio_reuses_source_dict_after_validation_error():
    source = {"data": "WA==", "audio_format": "wav"}
    with pytest.raises(pydantic.ValidationError, match="typo"):
        dspy.Audio(source, typo="x")
    assert dspy.Audio(source).data == "WA=="


def test_audio_validate_instance():
    audio = dspy.Audio(data="WA==", audio_format="wav")
    assert dspy.Audio.validate_input(audio) == {"data": "WA==", "audio_format": "wav"}


@pytest.mark.parametrize(
    "input_format, expected_format",
    [
        # Case 1: Standard format (no change)
        ("wav", "wav"),
        ("mp3", "mp3"),
        # Case 2: The 'x-' prefix
        ("x-wav", "wav"),
        ("x-mp3", "mp3"),
        ("x-flac", "flac"),
        # Case 3: The edge case
        ("my-x-format", "my-x-format"),
        ("x-my-format", "my-format"),
        # Case 4: Empty string and edge cases
        ("", ""),
        ("x-", ""),
    ],
)
def test_normalize_audio_format(input_format, expected_format):
    """
    Tests that the _normalize_audio_format helper correctly removes 'x-' prefixes.
    This single test covers the logic for from_url, from_path, and encode_audio.
    """
    assert _normalize_audio_format(input_format) == expected_format
