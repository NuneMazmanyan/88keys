"""Cloak MAESTRO-Wild pieces and measure how much transcription they still allow.

For each piece: cloak the clean audio against the reference model, then transcribe the
original and the cloaked version, both as-is and after being "re-recorded" with the
MAESTRO-Wild *test* rooms / noises / phone chain (same seed for both, so pairs differ
only by the cloak). Outputs (outputs/cloak/<tag>/):
  audio/<id>_original.flac, audio/<id>_cloaked.flac   listen to these
  results.csv      one row per piece x condition x version (all metrics)
  pieces.csv       SNR, energy above the masking limit, seconds per piece
  summary.md       note F1 original vs cloaked per condition

  python scripts/run_cloak.py --max-pieces 3 --max-seconds 30 --steps 60
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from pianoscribe.data.audio import SAMPLE_RATE, load_audio, save_flac
from pianoscribe.data.notes import Performance, crop
from pianoscribe.eval import wild
from pianoscribe.eval.metrics import evaluate
from pianoscribe.security.cloak import CloakConfig, ReferenceTarget, Transforms, cloak
from pianoscribe.transcribers.reference import ReferenceTranscriber


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wild", type=Path, default=Path("data/processed/maestro_wild"))
    ap.add_argument("--rirs", type=Path, default=Path("data/raw/rirs_noises/RIRS_NOISES"))
    ap.add_argument("--out", type=Path, default=Path("outputs/cloak"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-pieces", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--margin-db", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no-eot", action="store_true")
    ap.add_argument(
        "--conditions", nargs="*", default=["clean", "reverb_medium", "noise_20", "phone"]
    )
    args = ap.parse_args()

    cfg = CloakConfig(margin_db=args.margin_db, steps=args.steps, lr=args.lr, eot=not args.no_eot)
    tag = args.tag or f"m{args.margin_db:g}_s{args.steps}_{'eot' if cfg.eot else 'noeot'}"
    out = args.out / tag
    (out / "audio").mkdir(parents=True, exist_ok=True)

    transcriber = ReferenceTranscriber()
    target = ReferenceTarget(transcriber._model)
    transforms = Transforms.from_rirs(args.rirs) if cfg.eot else None

    cat = wild.catalog(args.rirs)
    test_irs = wild.ir_bank(args.rirs, cat["irs"]["test"])
    test_noises = [wild.load_mono(args.rirs / f) for f in cat["noises"]["test"]]
    test_noises = [n for n in test_noises if len(n) > SAMPLE_RATE]
    conds = [wild.CONDITION_BY_NAME[c] for c in args.conditions]

    def transcribe(audio: np.ndarray) -> Performance:
        with contextlib.redirect_stdout(io.StringIO()):  # the package prints every segment
            return transcriber.transcribe(audio)

    ids = pd.read_csv(args.wild / "manifest.csv")["id"].tolist()[: args.max_pieces]
    rows, pieces = [], []
    for pid in tqdm(ids, desc="pieces"):
        x = load_audio(args.wild / "clean" / f"{pid}.flac")[: int(args.max_seconds * SAMPLE_RATE)]
        ref = crop(Performance.load(args.wild / "labels" / f"{pid}.npz"), len(x) / SAMPLE_RATE)

        res = cloak(x, target, cfg, transforms)
        save_flac(out / "audio" / f"{pid}_original.flac", x)
        save_flac(out / "audio" / f"{pid}_cloaked.flac", res.audio)
        pieces.append(
            {"id": pid, "snr_db": res.snr_db, "excess": res.excess, "seconds": res.seconds,
             "loss_start": res.loss_history[0], "loss_end": res.loss_history[-1]}
        )  # fmt: skip

        for cond in conds:
            for version, audio in (("original", x), ("cloaked", res.audio)):
                heard = audio if cond.name == "clean" else wild.degrade(
                    audio, cond, pid, test_irs, test_noises
                )  # fmt: skip
                m = evaluate(ref, transcribe(heard))
                rows.append({"id": pid, "condition": cond.name, "version": version, **m})
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        pd.DataFrame(pieces).to_csv(out / "pieces.csv", index=False)

    write_summary(out, pd.DataFrame(rows), pd.DataFrame(pieces), cfg, args)
    print((out / "summary.md").read_text())


def write_summary(out: Path, df: pd.DataFrame, pieces: pd.DataFrame, cfg, args) -> None:
    order = [c for c in args.conditions if c in set(df["condition"])]
    lines = [
        "# Transcription cloak vs the reference model",
        "",
        f"{len(pieces)} pieces x {args.max_seconds:g} s. Masking margin {cfg.margin_db:g} dB, "
        f"{cfg.steps} steps, robustness training {'on' if cfg.eot else 'off'}.",
        "",
        f"Mean SNR of the cloak: {pieces['snr_db'].mean():.1f} dB. Perturbation energy above "
        f"the masking limit: {100 * pieces['excess'].mean():.2f} %. "
        f"Cloaking time: {pieces['seconds'].sum() / (len(pieces) * args.max_seconds):.1f} s "
        "per second of audio (CPU).",
        "",
    ]
    for metric, title in (("note_f1", "Note F1"), ("note_r", "Notes recovered (recall)")):
        t = df.pivot_table(index="condition", columns="version", values=metric, aggfunc="mean")
        t = (100 * t.loc[order, ["original", "cloaked"]]).round(1)
        t["drop"] = (t["original"] - t["cloaked"]).round(1)
        lines += [f"## {title} (%)", "", t.to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
