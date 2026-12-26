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
    _is_mp4_embeddable_cover,
    assemble_m4b,
    build_ffmpeg_command,
)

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


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
class TestWebpCoverEndToEnd:
    """Real FFmpeg: a WebP named cover.jpg used to fail the whole M4B."""

    def test_m4b_is_built_with_the_cover_attached(self, tmp_path):
        from PIL import Image

        cover = tmp_path / "cover.jpg"
        Image.new("RGB", (32, 32), (200, 40, 40)).save(cover, format="WEBP")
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
