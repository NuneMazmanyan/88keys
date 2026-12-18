# Transcription cloak: first results (Mac, CPU)

Target: the reference transcription model. Audio: MAESTRO-Wild test pieces, first 10 s.
Re-recording conditions use the MAESTRO-Wild *test* rooms and noises; robustness training
(EOT) uses only the *training* rooms and noises. Each row is a separate run.

## Single clip (1 piece x 10 s, 100 steps unless noted)

| Run | Margin | EOT | SNR (dB) | Note F1 clean: orig → cloaked | Note F1 phone: orig → cloaked |
|---|---|---|---|---|---|
| linear loss, 60 steps | 20 dB | on | 23.7 | 98.5 → 97.1 | 95.7 → 89.2 |
| log loss | 20 dB | on | 22.8 | 98.5 → 90.4 | 95.7 → 84.2 |
| log loss | 10 dB | on | 19.3 | 98.5 → 85.7 | 95.7 → **61.1** |
| log loss | 10 dB | off | 19.1 | 98.5 → **57.5** | 95.7 → 63.5 |

## Three clips (3 pieces x 10 s, margin 10 dB, EOT on, 100 steps)

Mean SNR 25.1 dB; perturbation energy above the masking limit 0.00 %.

| Condition | Note F1 original | Note F1 cloaked | Recall original | Recall cloaked |
|---|---|---|---|---|
| clean | 97.9 | 92.5 | 96.9 | 96.8 |
| reverb_medium | 92.6 | 88.3 | 93.3 | 94.0 |
| noise_20 | 97.0 | 93.3 | 98.1 | 97.8 |
| phone | 96.4 | 84.0 | 96.9 | 96.6 |

## What this shows

1. **The method works in principle.** The loss falls steadily and, on one clip, note F1
   drops from 98.5 % to 57.5 % with the perturbation 10 dB under the music in every bin.
2. **Not yet strong enough.** Averaged over three clips the drop is 4–12 points. The
   F1 loss comes from *added* wrong notes (precision); real notes are almost all still
   found (recall ~97 %). Erasing notes under a masking limit is hard.
3. **Trade-offs are visible.** A looser limit (10 vs 20 dB) helps a lot. Robustness
   training costs effect on clean audio but helps after phone re-recording.
4. **Compute is the bottleneck.** 100 steps take ~55 s of CPU per second of audio
   (Apple GPU fails on the model's GRU layers). Published audio attacks use 1000+ steps.

## Next steps

- Run 1000+ steps on the GPU (YSU / Lambda).
- Add a second objective that deliberately floods the transcription with fake notes, since
  that is what the model is already most vulnerable to.
- Target the post-processing more directly (onset peaks above 0.3).
- Replace the simple masking proxy with a full psychoacoustic model and run a listening test.
