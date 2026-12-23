# What changed on development audio

The development set contains 191 GO paths from the validation split. Each short negative profile lasts four minutes. One false wake would be 15 per hour, so a qualifying development point has zero. With no wakes the one-sided 95% Poisson upper limit is about 45/h. These checks rank checkpoints and cannot certify a low rate.

## Worst of clean, 20 and 10 dB

Each cell is the minimum number of matched commands out of 191 at the best eligible development policy for that checkpoint. Different checkpoints can have different cutoffs. All use seed 7319 and 100 updates of 100 examples per epoch, with identical first 12 learning rates. [Eight registered comparisons](controls.json.gz) and [two supplementary screens](screen.json) include the histories.

|Recognizer and training change|4 epochs|8 epochs|12 epochs|
|---|---:|---:|---:|
|R4 native, cell statistics|3|4|4|
|R4 native, band statistics|1|1|2|
|CNN native, band statistics|4|6|1|
|CNN new 256/256|2|6|0|
|CNN new 256/128|0|5|4|
|CNN 512/256 baseline|1|9|5|
|Same without masks|15|12|25|
|Same with mining|1|2|15|
|Same with auxiliary word loss|0|4|7|
|Same with inverse resampling|2|3|7|

The 12-epoch broad sampler reached 72,000 of 81,737 negative paths without mining and 61,500 with mining. Inverse resampling repeated 50,152 of 120,000 indices within batches. It changes both the number of unique training views and the class mix. The auxiliary head excluded partially visible spans and rows with distractors. Neither intervention led. The overlap control uses 127 frames and different dilations, the short control a four-tap stem. The results do not isolate frequency resolution. Disabling masks helped in this short screen. A full-duration matched comparison would be needed to choose that change. No screening result was substituted for the preregistered finalist.

## Primary training and the low-rate constraint

The [primary history](7319/history.json) includes all 50 epochs, 5,000 updates and 500,000 examples. Of 300,000 other speech draws, 232,500 came from the broad sampler and 67,500 from the hard pool. The pool is small, only 74 windows from two minutes of training mixtures at each refresh. These are repeated exposures. Final loss 0.1582. The minimum primary count rose from 15 at epoch 12 to 48 at epoch 50, with reversals along the way. Both training length and a second mining refresh changed.

[Development diagnostics](7319/diagnose.json.gz) compare clean GO views at zero log odds. The native aligned view gave 123/191 positive scores. Ending the input at estimated word end gave 146, ending 128 ms later 173 and 256 ms later 164. Ending 256 ms early gave 18. At the same zero cutoff 41/214 NO, 13/80 FOLLOW, 11/102 DOG, 9/193 FOUR and 4/213 OFF clips scored positive. This is a diagnostic score count. It cannot predict event recall or emitted false wakes. The word tails explain why a permissive cutoff is risky.

At the development policy (high 6, medium 4, low −2, refractory 256 ms), the continuous FP32 counts were 72/61/48/23/14 across the five conditions. Both gates kept 72/61/48. At 0 and −5 dB the 80/32 gate kept 22/8 and the 48/16 gate kept 21/8. Shortening the gate reduced dense development ticks from 985 to 648. The main comparison retains 80/32.

On the trained model, valid and selective histories were checked against recomputation on four concatenated development clips. The maximum selective FP32 absolute error was 3.82e−6. Folded score drift on 100 training views was at most 5.73e−6. Simulated PTQ drift reached 0.864 log odds. The selective fake-quantized cache matched its own graph on this check. See [development scales, saturation and rank](7319/dev.json). Ranges used a single 100-view training batch, a limited sample of the noise and startup distribution. Fake-quantized rank correlation was 0.9838. Counts were 72/58/48/23/12 even after a fresh development grid search. Losing 3/191 at 20 dB triggered the [single four-epoch recovery](7319/qat.json.gz), which gave 69/59/43/22/14. Retain PTQ for sensitivity only. Recovery did not restore the primary results. Neither simulates integer DSP or proves hardware readiness.

## Recording and boundary audit

[Source evidence](sources.json) covers all 35 words. There are 3,106 GO and 81,737 other training paths from 2,112 speakers. Their byte-distinct counts are 3,041 and 80,109. No digest crossed used roles. Development and calibration share different segments of the same running-tap recording. Test uses pink noise and doing-the-dishes. The 330 test GO paths represent 322 byte-distinct files and 314 seconds. The 8,638 other paths represent 8,383 distinct files and 8,229 seconds. The ten-hour profiles repeat sources. The unused 45 speakers were kept out.

In a 40-clip automated boundary check, reducing the active threshold from 12% to 6% of peak frame amplitude moved three sampled ends by more than 80 ms, including two test GO clips. This is not a human transcription. Keep the original labels and interpret the ±80 ms sensitivity cautiously. No new independent room, conversation, music or embedded-word samples were added.

### Separate calibration-only check

[Primary PTQ calibration evidence](7319/ptq_cal.json.gz) uses the original training ranges and 10 hours per negative profile. At the frozen FP32 high 6 and release below −2, simulated PTQ achieved 40/30/21 of 181 against 43/32/23 FP32. False wakes were 0/0/2/1/0 versus FP32 0/0/0/2/1 for silence/W0/W1/W2/W3. Searching the same calibration grid changed the preferred release cutoff to −4 but recovered no primary hits. Counts of clipped activation values include overlap in the batched continuous implementation. This separate sensitivity check never evaluated a new candidate on the locked test set.
