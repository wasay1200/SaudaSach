# FYP-I completion experiments

Protocol: `docs/EXTENDED_PROTOCOL.md`. The test partition was already opened once for the first study, so these are supplementary results on an already-seen partition. All choices were frozen on development data before the single extended test pass.

## E1 Causal TCN against the CNN (mean ± sd balanced accuracy %, 3 seeds)

| Condition | CNN ordinary | CNN augmented | TCN ordinary | TCN augmented |
|---|---:|---:|---:|---:|
| clean | 91.0 ± 2.0 | 89.3 ± 0.1 | 82.6 ± 3.7 | 87.6 ± 1.9 |
| noise20 | 86.3 ± 1.2 | 87.3 ± 0.6 | 80.2 ± 2.4 | 87.6 ± 1.0 |
| noise10 | 82.3 ± 2.9 | 87.4 ± 1.5 | 75.9 ± 5.5 | 89.0 ± 0.5 |
| noise5 | 75.8 ± 1.1 | 84.3 ± 4.4 | 69.1 ± 6.1 | 85.6 ± 2.7 |
| opus24 | 90.4 ± 1.9 | 89.3 ± 0.8 | 87.6 ± 2.7 | 88.5 ± 0.9 |
| gsm13 | 86.5 ± 1.4 | 88.5 ± 0.5 | 86.4 ± 0.9 | 88.1 ± 1.1 |
| noise10_opus24 | 84.0 ± 1.5 | 87.7 ± 1.3 | 77.0 ± 5.0 | 88.8 ± 0.1 |
| noise10_gsm13 | 87.6 ± 0.2 | 88.5 ± 0.6 | 85.0 ± 2.2 | 87.6 ± 0.2 |
| opus12 | 89.8 ± 1.9 | 88.9 ± 1.2 | 88.2 ± 1.9 | 88.8 ± 0.4 |

Development-selected TCN: **tcn_augmented_seed123**.

## E2 Generator held out from training (augmented CNN, 3 seeds; genuine + held-out family test clips)

| Held-out family | Condition | BA % | EER % | FPR % |
|---|---|---:|---:|---:|
| tacotron | clean | 82.9 ± 2.5 | 16.1 ± 2.1 | 14.7 ± 5.9 |
| tacotron | noise10 | 84.1 ± 1.1 | 17.0 ± 0.5 | 19.5 ± 2.5 |
| tacotron | opus24 | 82.6 ± 2.6 | 16.2 ± 2.1 | 14.5 ± 5.9 |
| tacotron | gsm13 | 79.3 ± 4.0 | 18.5 ± 0.9 | 17.9 ± 1.2 |
| tts | clean | 83.3 ± 5.2 | 20.8 ± 8.4 | 0.8 ± 0.8 |
| tts | noise10 | 88.8 ± 2.3 | 11.7 ± 0.6 | 13.9 ± 4.0 |
| tts | opus24 | 81.6 ± 3.3 | 21.6 ± 7.5 | 0.3 ± 0.2 |
| tts | gsm13 | 81.4 ± 0.6 | 22.9 ± 5.6 | 6.8 ± 2.0 |

## E3 Evidence duration (2 s windows every 0.5 s)

Aggregation rule chosen on development data: {'cnn_augmented_seed123': 'median', 'tcn_augmented_seed123': 'mean'}.

### cnn_augmented_seed123

| Condition | Duration | BA % | FPR % | EER % | Inconclusive % |
|---|---|---:|---:|---:|---:|
| clean | 2s | 90.0 | 15.7 | 11.0 | 5.6 |
| clean | 4s | 89.7 | 17.0 | 10.7 | 3.9 |
| clean | 6s | 89.5 | 17.0 | 11.5 | 3.9 |
| noise10 | 2s | 85.3 | 28.4 | 12.5 | 10.5 |
| noise10 | 4s | 85.8 | 27.5 | 13.2 | 10.3 |
| noise10 | 6s | 85.6 | 27.7 | 14.0 | 11.6 |
| opus24 | 2s | 89.5 | 15.0 | 11.5 | 6.0 |
| opus24 | 4s | 89.5 | 16.5 | 11.0 | 4.1 |
| opus24 | 6s | 88.8 | 16.5 | 12.0 | 4.7 |
| gsm13 | 2s | 88.4 | 18.9 | 12.7 | 6.9 |
| gsm13 | 4s | 88.8 | 19.4 | 12.4 | 5.6 |
| gsm13 | 6s | 89.0 | 18.5 | 12.8 | 6.5 |

### tcn_augmented_seed123

| Condition | Duration | BA % | FPR % | EER % | Inconclusive % |
|---|---|---:|---:|---:|---:|
| clean | 2s | 89.3 | 18.5 | 9.6 | 13.7 |
| clean | 4s | 89.3 | 18.4 | 8.6 | 14.1 |
| clean | 6s | 89.0 | 17.4 | 9.0 | 14.4 |
| noise10 | 2s | 89.4 | 18.0 | 13.3 | 4.7 |
| noise10 | 4s | 89.7 | 17.7 | 13.2 | 4.8 |
| noise10 | 6s | 89.6 | 17.5 | 13.9 | 5.5 |
| opus24 | 2s | 89.6 | 14.7 | 9.8 | 11.0 |
| opus24 | 4s | 89.9 | 13.9 | 9.8 | 9.3 |
| opus24 | 6s | 89.8 | 13.5 | 10.1 | 8.6 |
| gsm13 | 2s | 88.5 | 15.2 | 11.8 | 9.7 |
| gsm13 | 4s | 89.2 | 14.0 | 10.4 | 8.6 |
| gsm13 | 6s | 89.7 | 13.2 | 11.2 | 8.9 |

Host CPU cost per 0.5 s update (one 2 s window, frontend + inference): cnn_augmented_seed123: median 2.3 ms, p95 2.5 ms; tcn_augmented_seed123: median 3.0 ms, p95 4.3 ms. Not a phone measurement.

## E4 Proposal metrics for every neural model (clean test)

| Model | Macro-F1 | Detection % at ≤5% dev-FPR threshold | Test FPR % at that threshold | Coverage % |
|---|---:|---:|---:|---:|
| cnn_augmented_seed123 | 0.893 | 21.1 | 0.0 | 95.8 |
| cnn_augmented_seed2024 | 0.893 | 29.2 | 0.0 | 92.1 |
| cnn_augmented_seed42 | 0.893 | 43.1 | 0.0 | 94.0 |
| cnn_augmented_without_tacotron_seed123 | 0.829 | 0.0 | 0.0 | 86.8 |
| cnn_augmented_without_tacotron_seed2024 | 0.794 | 0.3 | 0.0 | 93.7 |
| cnn_augmented_without_tacotron_seed42 | 0.836 | 0.0 | 0.0 | 87.3 |
| cnn_augmented_without_tts_seed123 | 0.846 | 6.4 | 0.0 | 95.3 |
| cnn_augmented_without_tts_seed2024 | 0.918 | 5.4 | 0.0 | 93.5 |
| cnn_augmented_without_tts_seed42 | 0.808 | 0.3 | 0.0 | 90.9 |
| cnn_ordinary_seed123 | 0.938 | 30.2 | 0.0 | 94.3 |
| cnn_ordinary_seed2024 | 0.891 | 13.7 | 0.0 | 95.7 |
| cnn_ordinary_seed42 | 0.899 | 13.5 | 0.0 | 92.9 |
| tcn_augmented_seed123 | 0.892 | 30.9 | 0.0 | 86.4 |
| tcn_augmented_seed2024 | 0.846 | 51.5 | 0.0 | 89.6 |
| tcn_augmented_seed42 | 0.883 | 31.2 | 0.0 | 94.6 |
| tcn_ordinary_seed123 | 0.844 | 11.8 | 0.0 | 87.7 |
| tcn_ordinary_seed2024 | 0.856 | 0.0 | 0.0 | 89.8 |
| tcn_ordinary_seed42 | 0.762 | 0.0 | 0.0 | 70.8 |
