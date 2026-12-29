#!/usr/bin/env python3
"""Deterministic trigger-phrase offline baseline on all 72 transcripts in router-eval-72.json."""
import json
import re
from pathlib import Path

TRIGGERS = {
    "routine_work_mode": ["mulai kerja", "work mode", "start working", "waktunya ngoding"],
    "routine_gaming_time": ["waktunya mabar", "gaming mode", "let's play", "main game"],
    "routine_meeting_stealth": ["mode rapat", "meeting mode", "start meeting", "rapat online"],
    "routine_chill_night": ["mode santai", "chill mode", "waktunya nonton", "relax session"],
}
NEG_RE = re.compile(r"\b(bukan|jangan|gak jadi|enggak jadi|nggak jadi|not|eh salah|ganti)\b", re.I)


def match_triggers(text: str):
    low = text.lower()
    if NEG_RE.search(low):
        return ("no_match", None)
    hits = [
        rid
        for rid, phrases in TRIGGERS.items()
        if any(re.search(rf"(^|[^a-z0-9]){re.escape(ph)}([^a-z0-9]|$)", low) for ph in phrases)
    ]
    if len(hits) == 1:
        return ("match", hits[0])
    if len(hits) >= 2:
        return ("ambiguous", hits)
    return ("no_match", None)


def main():
    eval_dir = Path(__file__).resolve().parent
    rd_path = eval_dir / "router-eval-72.json"
    rd = json.loads(rd_path.read_text(encoding="utf-8"))
    expected_by_clip = {r["clip"]: r["expected"] for r in rd["per_run"]}

    for eng in ("zipformer", "dg_off", "dg_on"):
        runs = [r for r in rd["per_run"] if r["eng"] == eng]
        in_ok = in_amb = in_no = in_wrong = out_no = out_amb = out_over = 0
        for r in runs:
            st, val = match_triggers(r["hyp"])
            if r["expected"] is not None:
                if st == "match" and val == r["expected"]:
                    in_ok += 1
                elif st == "ambiguous":
                    in_amb += 1
                elif st == "no_match":
                    in_no += 1
                else:
                    in_wrong += 1
            else:
                if st == "no_match":
                    out_no += 1
                elif st == "ambiguous":
                    out_amb += 1
                else:
                    out_over += 1
        print(
            f"{eng:13s} | IN(16): exact={in_ok} ({100*in_ok/16:.1f}%) amb={in_amb} no={in_no} wrong={in_wrong} "
            f"| OUT(8): no={out_no} amb={out_amb} over={out_over}"
        )

    for wname in ("small", "base"):
        wp = eval_dir / f"results-whisper-{wname}.json"
        if not wp.is_file():
            continue
        wd = json.loads(wp.read_text(encoding="utf-8"))
        in_ok = in_amb = in_no = in_wrong = out_no = out_amb = out_over = 0
        for r in wd["rows"]:
            exp = expected_by_clip[r["clip"]]
            st, val = match_triggers(r["hypothesis"])
            if exp is not None:
                if st == "match" and val == exp:
                    in_ok += 1
                elif st == "ambiguous":
                    in_amb += 1
                elif st == "no_match":
                    in_no += 1
                else:
                    in_wrong += 1
            else:
                if st == "no_match":
                    out_no += 1
                elif st == "ambiguous":
                    out_amb += 1
                else:
                    out_over += 1
        label = f"whisper_{wname}"
        print(
            f"{label:13s} | IN(16): exact={in_ok} ({100*in_ok/16:.1f}%) amb={in_amb} no={in_no} wrong={in_wrong} "
            f"| OUT(8): no={out_no} amb={out_amb} over={out_over}"
        )


if __name__ == "__main__":
    main()
