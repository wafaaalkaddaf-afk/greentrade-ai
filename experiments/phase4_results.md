# Phase 4 results (validation set, generated from the log)

## tune_learning_rate

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| tune_learning_rate_0.0003 | 25696 | 47 | 12.267 | 11.218 | 18.148 | 0.6512 |
| tune_learning_rate_0.003 | 25696 | 11 | 12.539 | 10.189 | 16.941 | 0.6961 |

## tune_batch_size

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| tune_batch_size_32 | 25696 | 19 | 11.972 | 10.338 | 17.211 | 0.6863 |
| tune_batch_size_128 | 25696 | 39 | 11.849 | 10.498 | 17.308 | 0.6828 |

## tune_optimizer

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| tune_optimizer_sgd | 25696 | 50 | 22.751 | 21.103 | 25.723 | 0.2993 |
| tune_optimizer_sgd_momentum | 25696 | 50 | 15.907 | 15.080 | 22.104 | 0.4826 |

## tune_units

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| tune_units_32 | 8800 | 42 | 12.733 | 11.297 | 17.605 | 0.6718 |
| tune_units_128 | 84064 | 19 | 12.000 | 9.289 | 16.152 | 0.7237 |

## abl_dropout

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_dropout_0.0 | 25696 | 13 | 12.822 | 10.200 | 16.859 | 0.6990 |

## abl_activation

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_activation_relu | 25696 | 14 | 13.326 | 10.889 | 17.699 | 0.6683 |
| abl_activation_sigmoid | 25696 | 50 | 13.347 | 11.968 | 18.865 | 0.6231 |

## abl_lstm_vs_gru_recurrent_params

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_lstm_vs_gru_recurrent_params_gru_74 | 26514 | 18 | 12.649 | 10.753 | 17.496 | 0.6759 |

## abl_calendar_features

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_calendar_features_False | 24416 | 19 | 15.042 | 10.962 | 18.126 | 0.6521 |

## abl_shuffle

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_shuffle_True | 25696 | 5 | 12.130 | 11.682 | 18.441 | 0.6399 |

## selected_validation

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| selected_validation | 84064 | 9 | 12.085 | 9.898 | 16.854 | 0.6992 |

## abl_augmentation_noise

| Run | Params | Best epoch | Train MAE | Val MAE | Val RMSE | Val R2 |
|---|---:|---:|---:|---:|---:|---:|
| reference | 25696 | 22 | 12.169 | 10.312 | 17.003 | 0.6938 |
| abl_augmentation_noise_0.02 | 25696 | 17 | 12.421 | 10.490 | 17.254 | 0.6847 |
| abl_augmentation_noise_0.05 | 25696 | 17 | 12.543 | 10.352 | 17.010 | 0.6936 |

## Selection protocol

Best observed validation candidate: tune_units_128 (9.2886 kWh).
Existing final seeds retain their historically frozen settings; they are not reselected after test evaluation.

## Final configuration

`{'model': 'lstm', 'units': '128', 'dropout': '0.2', 'activation': 'tanh', 'learning_rate': '0.003', 'batch_size': '64', 'optimizer': 'adam', 'clipnorm': '1.0', 'shuffle': 'False', 'calendar_features': 'True', 'noise': '0.0'}`

Seeds: 42, 43, 44

- val_mae_kwh: 10.1529 ± 0.3098
- val_rmse_kwh: 17.1320 ± 0.1254
- val_r2: 0.6892 ± 0.0045
