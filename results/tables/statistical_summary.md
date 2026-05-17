# Statistical Summary

## ablation_no_recovery
- Runs: 300
- Mission success mean: 0.683
- Crash mean: 0.000
- Minimum clearance mean/std: 5.052 / 3.308
- Safety violations mean/std: 0.933 / 3.290

## ablation_no_rehandover
- Runs: 300
- Mission success mean: 0.793
- Crash mean: 0.007
- Minimum clearance mean/std: 4.705 / 2.940
- Safety violations mean/std: 80.910 / 164.973

## ablation_no_shield
- Runs: 300
- Mission success mean: 0.700
- Crash mean: 0.293
- Minimum clearance mean/std: 4.033 / 3.003
- Safety violations mean/std: 1.250 / 1.982

## ablation_no_trust
- Runs: 300
- Mission success mean: 0.747
- Crash mean: 0.060
- Minimum clearance mean/std: 4.290 / 2.595
- Safety violations mean/std: 1.353 / 3.442

## auth_only
- Runs: 300
- Mission success mean: 0.613
- Crash mean: 0.387
- Minimum clearance mean/std: 5.547 / 3.784
- Safety violations mean/std: 1.383 / 1.982

## cloud_only
- Runs: 300
- Mission success mean: 0.220
- Crash mean: 0.780
- Minimum clearance mean/std: 5.455 / 3.731
- Safety violations mean/std: 1.773 / 1.751

## conventional_failsafe
- Runs: 300
- Mission success mean: 0.517
- Crash mean: 0.483
- Minimum clearance mean/std: 5.546 / 3.785
- Safety violations mean/std: 1.477 / 1.933

## cps_capsule
- Runs: 300
- Mission success mean: 0.783
- Crash mean: 0.000
- Minimum clearance mean/std: 4.212 / 2.375
- Safety violations mean/std: 0.623 / 2.280

## emergency_landing_no_rehandover
- Runs: 300
- Mission success mean: 0.000
- Crash mean: 0.000
- Minimum clearance mean/std: 19.772 / 0.976
- Safety violations mean/std: 0.000 / 0.000

## obstacle_aware_failsafe
- Runs: 300
- Mission success mean: 0.707
- Crash mean: 0.093
- Minimum clearance mean/std: 5.944 / 3.177
- Safety violations mean/std: 89.267 / 182.018

## robust_local_fallback
- Runs: 300
- Mission success mean: 0.323
- Crash mean: 0.677
- Minimum clearance mean/std: 3.457 / 3.966
- Safety violations mean/std: 4.200 / 7.232

## shield_only
- Runs: 300
- Mission success mean: 0.793
- Crash mean: 0.097
- Minimum clearance mean/std: 3.995 / 3.408
- Safety violations mean/std: 39.807 / 106.556

## simplex_backup
- Runs: 300
- Mission success mean: 0.833
- Crash mean: 0.097
- Minimum clearance mean/std: 3.985 / 3.417
- Safety violations mean/std: 22.110 / 52.044

## trust_only
- Runs: 300
- Mission success mean: 0.243
- Crash mean: 0.757
- Minimum clearance mean/std: 3.215 / 4.069
- Safety violations mean/std: 3.193 / 3.374

## Paired McNemar-Style Binary Comparisons

- `crash`: `cloud_only` vs `cps_capsule`: n10=234, n01=0, continuity-corrected chi2=232.004, p~0.0000
- `mission_success`: `cloud_only` vs `cps_capsule`: n10=0, n01=169, continuity-corrected chi2=167.006, p~0.0000
- `crash`: `conventional_failsafe` vs `cps_capsule`: n10=145, n01=0, continuity-corrected chi2=143.007, p~0.0000
- `mission_success`: `conventional_failsafe` vs `cps_capsule`: n10=4, n01=84, continuity-corrected chi2=70.920, p~0.0000
- `crash`: `shield_only` vs `cps_capsule`: n10=29, n01=0, continuity-corrected chi2=27.034, p~0.0000
- `mission_success`: `shield_only` vs `cps_capsule`: n10=31, n01=28, continuity-corrected chi2=0.068, p~0.7946
- `crash`: `simplex_backup` vs `cps_capsule`: n10=29, n01=0, continuity-corrected chi2=27.034, p~0.0000
- `mission_success`: `simplex_backup` vs `cps_capsule`: n10=44, n01=29, continuity-corrected chi2=2.685, p~0.1013
