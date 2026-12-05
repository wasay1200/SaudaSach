# FYP-I completion experiments (declared before execution)

The first frozen study (`docs/EXPERIMENT_PROTOCOL.md`) did not run four model-side items promised in the FYP-I proposal and Gantt chart. This protocol completes them without changing the first study, its split, its models or its reported numbers. App, Android, device and participant work remains FYP-II scope.

## Status of the test partition

The grouped test partition was opened once for the first study (`reports/final_test_access.json`). These experiments reuse it because no other labelled Urdu test set is available. Their results are therefore supplementary evidence on an already-seen partition, not an independent confirmation. To limit this, every model, threshold, operating point and aggregation rule below is chosen on development data and frozen (hashed in `artifacts/extended/selection.json` and `reports/extended/duration_rule.json`) before the single extended test pass. Nothing is retuned after test scoring.

## E1 Causal TCN comparator (proposal objective 2; Gantt 3.3)

A small causal temporal convolutional network over the same 64-band log-mel frames: a 1×1 input projection to 32 channels, four residual blocks of left-padded dilated convolutions (kernel 3, dilations 1, 2, 4, 8), and a per-frame 1×1 head. Each frame logit depends only on the current and previous 60 frames (0.6 s); the window score is the mean of frame logits. About 28k parameters against 21k for the CNN. Ordinary and augmented variants, seeds 42, 123 and 2024, with the CNN's optimizer, batch size, epoch cap, patience, augmentation recipe, normalization rule and development selection rule.

## E2 Generator-held-out neural evaluation (proposal objective 4, RQ2; Gantt 5.2)

The augmented CNN configuration is retrained twice per seed: once without the Tacotron family and once without the VITS-TTS family in both training and development (normalization statistics are recomputed from the remaining clean training windows). Each is tested on genuine plus the excluded family from the grouped test partition. This is a within-corpus generator shift; the external RVC test in the proposal needs consented recordings and is deferred to FYP-II.

## E3 Evidence duration and score aggregation (RQ3; Gantt 5.3, model side only)

The deployed CNN and the development-selected TCN score the first 2, 4 and 6 seconds of each clip with 2 s windows every 0.5 s, under clean, noise10, Opus24 and GSM conditions with the same deterministic degradations as the main caches. The aggregation rule (mean or median of window logits) is chosen per model on development balanced accuracy averaged over the four conditions and three durations. Reported per duration: balanced accuracy, false-positive rate, EER, inconclusive rate and coverage. Processing cost per 0.5 s update is measured on the CPU host only; Android latency, memory and time to first stable result belong to FYP-II.

## E4 Proposal metrics missing from the first report

For every CNN and TCN and every test condition: macro-F1; detection rate at the operating point whose pooled development false-positive rate is at most 5% (the proposal's false-alarm target); and three-outcome coverage, inconclusive rate and balanced accuracy among decided clips using each model's development uncertainty band.

## Not attempted in FYP-I, with reasons

- RVC voice-conversion pilot and supplementary consented Urdu and Urdu–English recordings: require participant consent, a collection procedure approved by the supervisor and recording sessions; moved to FYP-II.
- Code-switched false-positive rate: depends on that collection.
- Android latency, peak memory, mobile feature parity and time to first stable result: depend on the app; FYP-II.
- MFCC-versus-LFCC ablation: optional in the proposal; not run.
