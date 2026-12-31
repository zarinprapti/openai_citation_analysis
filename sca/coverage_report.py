"""Measure page-feature coverage in an existing citemodel run, without refitting."""
import argparse
import csv
from pathlib import Path


def coverage(rows):
    """Count page appearances, pooling repeats of the same prompt."""
    counts = {None: [0, 0, 0, 0]}
    for row in rows:
        prompt = str(row["prompt_id"] or "").strip()
        cited, scraped = str(row["cited"]), str(row["scraped"])
        if not prompt or cited not in ("0", "1") or scraped not in ("0", "1"):
            raise ValueError("Expected a prompt ID and binary cited and scraped flags")
        for key in (None, prompt):
            group = counts.setdefault(key, [0, 0, 0, 0])
            offset = 0 if cited == "1" else 2
            group[offset] += 1
            group[offset + 1] += int(scraped)

    result = []
    for prompt, (c, cs, u, us) in counts.items():
        gap = 100 * (cs / c - us / u) if c and u else None
        result.append(dict(scope="overall" if prompt is None else "prompt",
                           prompt_id=prompt, cited_total=c, cited_with_features=cs,
                           cited_pct=round(100 * cs / c, 2) if c else None,
                           uncited_total=u, uncited_with_features=us,
                           uncited_pct=round(100 * us / u, 2) if u else None,
                           gap_pp=round(gap, 2) if gap is not None else None))
    return result


def write_report(rows, folder):
    report = coverage(rows)
    with (folder / "page_coverage.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    total = report[0]
    gap = total["gap_pp"]
    note = (f"Page features available for {total['cited_with_features']}/{total['cited_total']} "
            f"cited and {total['uncited_with_features']}/{total['uncited_total']} uncited "
            "page appearances. ")
    if gap is None:
        note += "Coverage comparison unavailable because a group is absent."
    else:
        note += f"Cited minus uncited coverage was {gap:+.2f} percentage points."
    return total, note


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing model_rows.csv")
    folder = parser.parse_args().folder
    with (folder / "model_rows.csv").open(encoding="utf-8-sig", newline="") as f:
        _, note = write_report(csv.DictReader(f), folder)
    print(note)
    print(folder / "page_coverage.csv")
