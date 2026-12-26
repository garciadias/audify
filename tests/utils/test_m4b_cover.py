"""Cover handling when assembling the final M4B.

EPUBs frequently ship a WebP payload named ``cover.jpg``; the MP4 muxer cannot
attach WebP, so it has to be converted before FFmpeg builds the M4B.
"""

import json
import shutil
import subprocess
from unittest.mock import patch

import pytest

from audify.utils.m4b_builder import (
    _convert_cover_to_jpeg,
    _is_mp4_embeddable_cover,
    assemble_m4b,
    build_ffmpeg_command,
)


def _ffmpeg_decodes_webp() -> bool:
    """True when an FFmpeg with a WebP decoder is on PATH."""
    if shutil.which("ffmpeg") is None:
        return False
    decoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-decoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return any(line.split()[1:2] == ["webp"] for line in decoders.splitlines())


needs_webp_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_decodes_webp(), reason="needs an FFmpeg with a WebP decoder"
)


def _write_webp(path):
    image = pytest.importorskip("PIL.Image")
    image.new("RGB", (32, 32), (200, 40, 40)).save(path, format="WEBP")


JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
WEBP_BYTES = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16


class TestCoverFormatDetection:
    def test_jpeg_named_jpg_is_embeddable(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        cover.write_bytes(JPEG_BYTES)
        assert _is_mp4_embeddable_cover(cover) is True

    def test_png_is_embeddable(self, tmp_path):
        cover = tmp_path / "cover.png"
        cover.write_bytes(PNG_BYTES)
        assert _is_mp4_embeddable_cover(cover) is True

    def test_webp_payload_named_jpg_is_not_embeddable(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        cover.write_bytes(WEBP_BYTES)
        assert _is_mp4_embeddable_cover(cover) is False

    def test_unreadable_file_falls_back_to_suffix(self, tmp_path):
        missing = tmp_path / "cover.jpg"
        assert _is_mp4_embeddable_cover(missing) is True


class TestBuildCommandWithWebpCover:
    def test_webp_cover_is_converted_and_embedded(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        cover.write_bytes(WEBP_BYTES)
        converted = tmp_path / "converted.jpg"
        converted.write_bytes(JPEG_BYTES)

        with (
            patch(
                "audify.utils.m4b_builder._convert_cover_to_jpeg",
                return_value=converted,
            ) as mock_convert,
            patch("tempfile.NamedTemporaryFile") as mock_temp,
            patch("shutil.copy") as mock_copy,
        ):
            mock_temp.return_value.name = str(tmp_path / "copy.jpg")
            command, cover_file = build_ffmpeg_command(
                tmp_path / "temp.m4b",
                tmp_path / "metadata.txt",
                tmp_path / "final.m4b",
                cover,
            )

        mock_convert.assert_called_once_with(cover)
        mock_copy.assert_called_once_with(converted, mock_temp.return_value.name)
        assert "-disposition:v" in command
        assert cover_file is not None

    def test_failed_conversion_builds_m4b_without_cover(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        cover.write_bytes(WEBP_BYTES)

        with patch(
            "audify.utils.m4b_builder._convert_cover_to_jpeg",
            return_value=None,
        ):
            command, cover_file = build_ffmpeg_command(
                tmp_path / "temp.m4b",
                tmp_path / "metadata.txt",
                tmp_path / "final.m4b",
                cover,
            )

        assert cover_file is None
        assert "-disposition:v" not in command
        assert command[command.index("-map") + 1] == "0:a"


class TestConvertCoverToJpeg:
    @needs_webp_ffmpeg
    def test_webp_becomes_a_jpeg(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        _write_webp(cover)
        jpeg = _convert_cover_to_jpeg(cover)
        try:
            assert jpeg is not None
            assert jpeg.read_bytes()[:3] == b"\xff\xd8\xff"
        finally:
            if jpeg:
                jpeg.unlink(missing_ok=True)

    def _created_temp(self, tmp_path):
        """Patch NamedTemporaryFile so the helper's temp file is visible."""
        target = tmp_path / "converted.jpg"

        class _Tmp:
            name = str(target)

            def __enter__(self):
                target.touch()
                return self

            def __exit__(self, *exc):
                return False

        return target, patch(
            "audify.utils.m4b_builder.tempfile.NamedTemporaryFile",
            return_value=_Tmp(),
        )

    def test_missing_ffmpeg_returns_none_and_cleans_up(self, tmp_path):
        target, tmp_patch = self._created_temp(tmp_path)
        with tmp_patch, patch(
            "audify.utils.m4b_builder.subprocess.run",
            side_effect=FileNotFoundError("ffmpeg"),
        ):
            assert _convert_cover_to_jpeg(tmp_path / "cover.webp") is None
        assert not target.exists()

    def test_failed_conversion_returns_none_and_cleans_up(self, tmp_path):
        target, tmp_patch = self._created_temp(tmp_path)
        with tmp_patch, patch(
            "audify.utils.m4b_builder.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "ffmpeg"),
        ):
            assert _convert_cover_to_jpeg(tmp_path / "cover.webp") is None
        assert not target.exists()

    def test_empty_output_returns_none_and_cleans_up(self, tmp_path):
        target, tmp_patch = self._created_temp(tmp_path)
        with tmp_patch, patch("audify.utils.m4b_builder.subprocess.run"):
            assert _convert_cover_to_jpeg(tmp_path / "cover.webp") is None
        assert not target.exists()


@needs_webp_ffmpeg
class TestWebpCoverEndToEnd:
    """Real FFmpeg: a WebP named cover.jpg used to fail the whole M4B."""

    def test_m4b_is_built_with_the_cover_attached(self, tmp_path):
        cover = tmp_path / "cover.jpg"
        _write_webp(cover)
        assert _is_mp4_embeddable_cover(cover) is False

        temp_m4b = tmp_path / "temp.m4b"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=1",
             "-c:a", "aac", "-y", str(temp_m4b)],
            check=True,
        )
        metadata = tmp_path / "metadata.txt"
        metadata.write_text(";FFMETADATA1\ntitle=Test\n")
        final = tmp_path / "final.m4b"

        assemble_m4b(temp_m4b, metadata, final, cover)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,codec_name:stream_disposition=attached_pic",
             "-of", "json", str(final)],
            check=True, capture_output=True, text=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        video = [s for s in streams if s["codec_type"] == "video"]
        assert len(video) == 1
        assert video[0]["codec_name"] == "mjpeg"
        assert video[0]["disposition"]["attached_pic"] == 1
