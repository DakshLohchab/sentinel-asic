# SENTINEL Phase 1.1 in one page

**Retire this version of NSSE. Keep the fixed frequency order as an experimental control. The speech detector also needs work before it would be useful.**

## What would a listener do?

Imagine a microphone recording 16,000 numbers per second. Every 16 milliseconds, a simple circuit could check whether the sound level has risen quickly. A circular buffer preserves the recent sound, including the beginning of a word. Only a suspicious sound needs a closer look. The verifier checks whether it heard “go” and can send a software wake event. An acoustic trigger alone never wakes the system.

## Does the original design keep working in silence?

Yes. NSSE means Noise-Aware Selective Spectral Escalation. It tries to decide which frequencies are worth computing first. It occasionally measures the background in one frequency band. Over one quiet minute that took **240,128 Goertzel recurrence steps**. Each step updates a frequency calculation for one audio sample. The neural network ran **zero times** during that minute.

The replacement gate used only the audio buffer and sound level during silence. It did zero frequency calculations. Real background speech was harder. In ten hours without “go”, it started 16,730 captures, spent about half its time active and still issued 29 wake events.

## Did measuring noise pay for itself?

A single frequency over a complete window costs 16,384 steps. Across the speech trials and ten negative hours, periodic NSSE avoided **244** such calculations compared with a fixed frequency order. Paying for the background measurements would have required avoiding **5,624**. Total frequency work rose **2.36%**.

Waiting until a trigger to measure old audio removed that idle cost. A short scan still raised total work by 1.40%. A longer scan raised it by 5.39%. Most of the work went to windows that contained no “go”. Avoiding unnecessary captures looks like a better research question than changing the order of sixteen frequencies again.

## Would it hear me?

The selected neural network found “go” fairly well in neatly positioned clips. In continuous audio, the old cutoff produced 506.5 false wakes per hour during calibration. Tightening the test enough to reach one per hour on that calibration recording discarded many real words.

With the decision rule frozen, the detector heard **120 of 1,650** spoken instances of “go” and missed 1,530. It issued **2.9 false wakes per hour** on the separate negative recording. Even without added background noise it heard only 57 of 330. Checking fragments early saved 1.66% of the frequency transforms and lost another five hits. The goals were 95% recall, at most one false wake per hour and a 30% saving at comparable quality.

These are software counts. The recordings repeat and some sources were seen in Phase 1. No chip power was measured. If research continues, prioritize distinguishing “go” from similar speech and testing on fresh recordings before considering hardware.

[Read the evidence and traces](../../results/phase1_1/REPORT.md) · [Reproduce the runs](REPRODUCE.md)
