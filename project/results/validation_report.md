# KWS data validation report

**Status: PASS**

| check | result |
|---|---|
| sample_rate_16k | {'violations': 0} |
| mono | {'violations': 0} |
| longer_than_1s | {'count': 0, 'action': 'trimmed to 1 s'} |
| shorter_than_1s | {'count': 3969, 'share': 0.09360849056603773, 'action': 'zero-padded at the end'} |
| near_silent_keyword_clips | {'count': 0, 'threshold_rms': 0.001, 'action': 'reported, kept (label noise candidates)'} |
| clipped_clips | {'count': 1681, 'action': 'reported, kept'} |
| speaker_overlap | {'train-val': 0, 'train-test': 0, 'val-test': 0} |
| identical_audio_across_splits | {'train-val': 0, 'train-test': 0, 'val-test': 0} |
| identical_audio_within_train | 713 |

## Class counts

| class | train | val | test |
|---|---|---|---|
| yes | 3228 | 397 | 419 |
| no | 3130 | 406 | 405 |
| up | 2948 | 350 | 425 |
| down | 3134 | 377 | 406 |
| left | 3037 | 352 | 412 |
| right | 3019 | 363 | 396 |
| on | 3086 | 363 | 396 |
| off | 2970 | 373 | 402 |
| stop | 3111 | 350 | 411 |
| go | 3106 | 372 | 402 |
| _silence_ | 3077 | 370 | 407 |
| _unknown_ | 3077 | 370 | 407 |
