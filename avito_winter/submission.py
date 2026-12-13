"""Shared helpers for exporting and packing predictions for the task."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import math
import zipfile
import zlib
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from typing import Iterable, Iterator, TextIO


DEFAULT_ARCHIVE = Path("DS Bootcamp Classic ML + LLM 27w1.zip")
TEST_MEMBER_SUFFIX = "/test.csv.gz"
PACK_HEADER = "BOOTCAMP-TOP10-1"
TOP_K = 10


@contextmanager
def open_test_csv(test_path: Path, archive_path: Path) -> Iterator[TextIO]:
    """Open a standalone test gzip or test.csv.gz inside the shared ZIP."""
    if test_path.is_file():
        with gzip.open(test_path, "rt", encoding="utf-8", newline="") as handle:
            yield handle
        return

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Не найден {test_path} и нет архива {archive_path} с test.csv.gz"
        )

    with zipfile.ZipFile(archive_path) as archive:
        members = [name for name in archive.namelist() if name.endswith(TEST_MEMBER_SUFFIX)]
        if len(members) != 1:
            raise FileNotFoundError(
                f"В {archive_path} ожидался один файл test.csv.gz, найдено: {len(members)}"
            )
        with archive.open(members[0]) as zipped_member:
            with gzip.GzipFile(fileobj=zipped_member, mode="rb") as compressed_csv:
                with io.TextIOWrapper(compressed_csv, encoding="utf-8", newline="") as handle:
                    yield handle


def write_submission_rows(
    rows: Iterable[tuple[str, str, float]], output_path: Path
) -> int:
    """Write `(search_id, item_id, score)` rows in the required CSV format."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(("search_id", "item_id", "score"))
        for line_number, (search_id, item_id, score) in enumerate(rows, start=2):
            score = float(score)
            if not search_id or not item_id or not math.isfinite(score):
                raise ValueError(f"Некорректные данные в строке {line_number}")
            writer.writerow((search_id, item_id, format(score, ".17g")))
            written += 1
    if written == 0:
        raise ValueError("Нельзя создать пустой файл предсказаний")
    return written


def write_submission(
    test_keys: Iterable[tuple[str, str]], scores: Iterable[float], output_path: Path
) -> int:
    """Export any model's scores, aligned to its `(search_id, item_id)` keys."""
    sentinel = object()

    def rows() -> Iterator[tuple[str, str, float]]:
        for position, (key, score) in enumerate(
            zip_longest(test_keys, scores, fillvalue=sentinel), start=1
        ):
            if key is sentinel or score is sentinel:
                raise ValueError("Число score не совпадает с числом пар test")
            try:
                search_id, item_id = key
            except (TypeError, ValueError) as error:
                raise ValueError(f"Некорректный ключ test в позиции {position}") from error
            yield str(search_id), str(item_id), float(score)

    return write_submission_rows(rows(), output_path)


def _read_predictions(path: Path) -> dict[tuple[str, str], float]:
    predictions: dict[tuple[str, str], float] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["search_id", "item_id", "score"]:
            raise ValueError("Ожидаются ровно три колонки: search_id,item_id,score")
        for line_number, row in enumerate(reader, start=2):
            search_id, item_id = row["search_id"], row["item_id"]
            if not search_id or not item_id:
                raise ValueError(f"Пустой идентификатор в прогнозах, строка {line_number}")
            try:
                score = float(row["score"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Некорректный score в строке {line_number}") from error
            if not math.isfinite(score):
                raise ValueError(f"score должен быть конечным, строка {line_number}")
            key = (search_id, item_id)
            if key in predictions:
                raise ValueError(f"Пара search_id,item_id повторяется: {key}")
            predictions[key] = score
    if not predictions:
        raise ValueError("Файл прогнозов пуст")
    return predictions


def _index_width(largest_group: int) -> int:
    if largest_group <= 256:
        return 1
    if largest_group <= 65536:
        return 2
    return 4


def pack_submission(
    predictions_path: Path,
    candidates_path: Path,
    archive_path: Path,
    output_path: Path,
) -> tuple[int, str]:
    """Validate predictions against test candidates and encode official payload."""
    predictions = _read_predictions(predictions_path)
    groups: dict[str, list[tuple[str, float]]] = {}
    with open_test_csv(Path(candidates_path), Path(archive_path)) as source:
        reader = csv.DictReader(source)
        required = {"search_id", "item_id"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"В test нужны колонки {sorted(required)}")
        candidate_count = 0
        for row in reader:
            search_id, item_id = row["search_id"], row["item_id"]
            key = (search_id, item_id)
            if not search_id or not item_id or key not in predictions:
                raise ValueError(f"Пара из test отсутствует в прогнозах: {key}")
            groups.setdefault(search_id, []).append((item_id, predictions.pop(key)))
            candidate_count += 1

    if predictions:
        raise ValueError(f"В прогнозах есть {len(predictions)} лишних пар, которых нет в test")
    if candidate_count == 0:
        raise ValueError("test-файл пуст")

    digest = hashlib.sha256()
    encoded_indices = bytearray()
    largest_group = 0
    for search_id in sorted(groups):
        candidates = sorted(groups[search_id], key=lambda item: item[0])
        largest_group = max(largest_group, len(candidates))
        position_by_item = {}
        for position, (item_id, _) in enumerate(candidates):
            if item_id in position_by_item:
                raise ValueError(f"Пара search_id,item_id дублируется в test: {(search_id, item_id)}")
            position_by_item[item_id] = position
            digest.update(
                f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8")
            )
        ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))[:TOP_K]
        for item_id, _ in ranked:
            # Width is chosen after all groups have been visited; keep positions temporarily.
            encoded_indices.extend(position_by_item[item_id].to_bytes(4, "little"))

    width = _index_width(largest_group)
    if width < 4:
        packed_indices = bytearray()
        for offset in range(0, len(encoded_indices), 4):
            position = int.from_bytes(encoded_indices[offset : offset + 4], "little")
            packed_indices.extend(position.to_bytes(width, "little"))
    else:
        packed_indices = encoded_indices

    test_id = digest.hexdigest()
    payload = base64.b64encode(zlib.compress(bytes(packed_indices), level=9)).decode("ascii")
    compact = f"{PACK_HEADER}\n{test_id}\n{payload}\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(compact, encoding="ascii")
    return candidate_count, test_id
