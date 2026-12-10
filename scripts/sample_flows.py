"""Run with Python 3 and pyarrow: python sample_flows.py ARCHIVE.zip [OUTPUT_DIR]"""
import argparse
import csv
import hashlib
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as acsv
import pyarrow.parquet as pq

TARGET = 500_000
FLOOR = 500
SEED = 2018


def batches(archive, member, columns):
    with archive.open(member) as stream:
        yield from acsv.open_csv(
            stream,
            read_options=acsv.ReadOptions(block_size=16 * 1024 * 1024),
            convert_options=acsv.ConvertOptions(
                include_columns=columns,
                column_types={column: pa.string() for column in columns},
                strings_can_be_null=False,
            ),
        )


def allocate(counts):
    quotas = {key: min(FLOOR, count) for key, count in counts.items()}
    remaining = min(TARGET, sum(counts.values())) - sum(quotas.values())
    if remaining < 0:
        raise ValueError("Minimum allocations exceed target")
    capacity = sum(counts.values()) - sum(quotas.values())
    if remaining == 0:
        return quotas
    remainders = {}
    for key in sorted(counts):
        extra, remainder = divmod(remaining * (counts[key] - quotas[key]), capacity)
        quotas[key] += extra
        remainders[key] = remainder
    leftover = min(TARGET, sum(counts.values())) - sum(quotas.values())
    for key in sorted(quotas, key=lambda key: (-remainders[key], key))[:leftover]:
        quotas[key] += 1
    return quotas


def sample(archive, out):
    members = []
    columns = None
    for member in archive.infolist():
        if not member.filename.lower().endswith(".csv"):
            continue
        date = re.search(r"(\d{2}-\d{2}-\d{4})\.csv$", member.filename, re.I)
        if date is None:
            raise ValueError(f"No capture date in {member.filename}")
        day = datetime.strptime(date[1], "%d-%m-%Y").date().isoformat()
        with archive.open(member) as stream:
            header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        if columns is None:
            columns = header
        if columns != header or len(set(header)) != len(header):
            raise ValueError(f"Unexpected header in {member.filename}")
        members.append((day, member.filename, member))
    if not members or "Label" not in columns or "capture_day" in columns:
        raise ValueError("Expected CSV members with a Label column")
    members.sort(key=lambda item: item[:2])

    original = Counter()
    for day, _, member in members:
        for batch in batches(archive, member, ["Label"]):
            for item in pc.value_counts(batch.column(0)).to_pylist():
                original[day, item["values"]] += item["counts"]
        print(f"Counted {member.filename}", flush=True)

    quotas = allocate(original)
    selected = {}
    for key in sorted(original):
        size = quotas[key]
        if size < original[key]:
            seed = hashlib.sha256(repr((SEED, key)).encode("utf-8")).digest()
            selected[key] = set(random.Random(seed).sample(range(original[key]), size))

    schema = pa.schema([(name, pa.string()) for name in columns + ["capture_day"]])
    path = out / "flows_sample.parquet"
    positions = Counter()
    label_index = columns.index("Label")
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for day, _, member in members:
            for batch in batches(archive, member, columns):
                indices = []
                for index, label in enumerate(batch.column(label_index).to_pylist()):
                    key = day, label
                    if key not in selected or positions[key] in selected[key]:
                        indices.append(index)
                    positions[key] += 1
                if indices:
                    rows = batch.take(pa.array(indices, type=pa.int32()))
                    writer.write_batch(rows.append_column(
                        "capture_day", pa.array([day] * len(indices), type=pa.string())
                    ))
            print(f"Sampled {member.filename}", flush=True)

    actual = Counter()
    saved = pq.ParquetFile(path)
    for batch in saved.iter_batches(columns=["Label", "capture_day"]):
        actual.update(zip(batch["capture_day"].to_pylist(), batch["Label"].to_pylist()))
    labels = {label for _, label in original}
    if (positions != original or actual != quotas or
            saved.metadata.num_rows != min(TARGET, sum(original.values())) or
            {label for _, label in actual} != labels):
        raise RuntimeError("Parquet verification failed")

    with (out / "stratum_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["capture_day", "Label", "original_count", "sampled_count"])
        for day, label in sorted(original):
            writer.writerow([day, label, original[day, label], actual[day, label]])
    print(f"Verified {saved.metadata.num_rows:,} of {sum(original.values()):,} rows, "
          f"{len(actual)} strata, {len(labels)} labels, {len({d for d, _ in actual})} days")
    print("Labels:", sorted(labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as source:
        sample(source, args.output)
