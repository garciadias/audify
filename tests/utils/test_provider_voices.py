"""A voice of one provider must never reach another provider.

Kokoro names a voice ``<language letter><f|m>_<name>``, over nine languages
(a, b, e, f, h, i, j, p, z). Only Kokoro can resolve such a name, so the
matrix below drives every letter and both genders through every provider and
asserts that nothing but Kokoro is handed one.
"""

import re

import pytest

from audify.utils.api_config import get_tts_config
from audify.utils.constants import (
    AWS_POLLY_VOICE,
    DEFAULT_SPEAKER,
    GOOGLE_TTS_DEFAULT_VOICE_BY_LANGUAGE,
    OPENAI_TTS_VOICE,
    QWEN_TTS_VOICE,
)

PROVIDERS = ("kokoro", "openai", "aws", "google", "qwen")
OTHER_PROVIDERS = tuple(p for p in PROVIDERS if p != "kokoro")

# Every language letter Kokoro ships, in both genders.
KOKORO_LETTERS = ("a", "b", "e", "f", "h", "i", "j", "p", "z")
KOKORO_GENDERS = ("f", "m")
KOKORO_VOICES = tuple(
    f"{letter}{gender}_dora" for letter in KOKORO_LETTERS for gender in KOKORO_GENDERS
)

# The shape of a Kokoro name, written here rather than imported, so the test
# does not agree with the code by construction.
_KOKORO_SHAPE = re.compile(r"^[a-z][fm]_")


def looks_like_a_kokoro_voice(voice: str) -> bool:
    return bool(_KOKORO_SHAPE.match(voice))


def test_the_matrix_covers_every_letter_and_gender():
    """Guard the parametrisation itself: 9 letters, 2 genders, 5 providers."""
    assert len(KOKORO_VOICES) == 18
    assert len(KOKORO_VOICES) * len(PROVIDERS) == 90
    assert looks_like_a_kokoro_voice(DEFAULT_SPEAKER)


@pytest.mark.parametrize("voice", KOKORO_VOICES)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_only_kokoro_receives_a_kokoro_voice(provider, voice):
    config = get_tts_config(provider=provider, voice=voice, language="en")

    if provider == "kokoro":
        assert config.voice == voice
        return

    assert config.voice != voice
    assert not looks_like_a_kokoro_voice(config.voice), (
        f"{provider} received the Kokoro voice {config.voice!r}"
    )


@pytest.mark.parametrize("provider", OTHER_PROVIDERS)
def test_the_default_speaker_does_not_reach_another_provider(provider):
    """DEFAULT_SPEAKER is the REST form default, so it is the likely leak."""
    config = get_tts_config(provider=provider, voice=DEFAULT_SPEAKER, language="en")
    assert config.voice != DEFAULT_SPEAKER


@pytest.mark.parametrize(
    ("kokoro_voice", "openai_voice"),
    [
        ("af_bella", "nova"),
        ("af_nicole", "shimmer"),
        ("af_sarah", "alloy"),
        ("am_adam", "onyx"),
        ("am_michael", "echo"),
        ("bf_emma", "fable"),
        ("bf_isabella", "nova"),
        ("bm_george", "echo"),
        ("bm_lewis", "onyx"),
    ],
)
def test_openai_keeps_its_nine_name_mapping(kokoro_voice, openai_voice):
    config = get_tts_config(provider="openai", voice=kokoro_voice, language="en")
    assert config.voice == openai_voice


@pytest.mark.parametrize("voice", ["ef_dora", "pf_dora", "zm_yunjian", "jf_alpha"])
def test_an_unmapped_kokoro_voice_falls_back_to_the_openai_default(voice):
    config = get_tts_config(provider="openai", voice=voice, language="en")
    assert config.voice == OPENAI_TTS_VOICE


def test_aws_falls_back_to_its_own_default():
    config = get_tts_config(provider="aws", voice="ef_dora", language="en")
    assert config.voice == AWS_POLLY_VOICE


def test_qwen_falls_back_to_its_own_default():
    config = get_tts_config(provider="qwen", voice="ef_dora", language="en")
    assert config.voice == QWEN_TTS_VOICE


@pytest.mark.parametrize("language", ["en", "es", "pt", "ja"])
def test_google_falls_back_to_its_default_for_the_language(language):
    config = get_tts_config(provider="google", voice="ef_dora", language=language)
    assert config.voice == GOOGLE_TTS_DEFAULT_VOICE_BY_LANGUAGE[language]


@pytest.mark.parametrize(
    ("provider", "voice"),
    [
        ("kokoro", "af_bella"),
        ("kokoro", "ef_dora"),
        # Phonon speaks the Kokoro API and names voices its own way.
        ("kokoro", "Zoey"),
        ("openai", "coral"),
        ("openai", "nova"),
        ("aws", "Lupe"),
        ("google", "pt-BR-Neural2-C"),
        ("qwen", "Vivian"),
    ],
)
def test_a_provider_keeps_a_voice_of_its_own(provider, voice):
    """The guard must recognise Kokoro names only, not every voice."""
    config = get_tts_config(provider=provider, voice=voice, language="en")
    assert config.voice == voice
