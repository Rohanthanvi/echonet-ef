# Ejection Fraction Estimation from Echocardiogram Video

Predicts left ventricular ejection fraction (EF) from apical four-chamber ultrasound video.
This is a research project, not a diagnostic tool.

## Method
- Data: EchoNet-Dynamic, 10,030 videos, official splits (7,465 train, 1,288 validation, 1,277 test)
- Model: R(2+1)D-18 pretrained on Kinetics-400, with a single regression output
- Input: 32 frames, every 2nd frame; random shift augmentation
- Training: MSE loss, SGD, 32 epochs on one NVIDIA T4; best epoch chosen by validation MAE
- Testing: average of 5 clips per video

## Test results
| Metric | Value |
|---|---|
| MAE (EF points) | 3.87 (95% CI 3.69 to 4.07) |
| RMSE | 5.11 |
| R² | 0.825 |
| Baseline MAE (training average) | 9.01 |

| True EF | Videos | MAE | Mean (predicted − true) |
|---|---|---|---|
| 40 or below | 160 | 5.91 | +4.07 |
| Above 40, below 50 | 125 | 5.09 | +2.68 |
| 50 or above | 992 | 3.39 | −0.52 |

![Predicted vs true EF](results/test_scatter.png)

## Limitations
- Low EF is overestimated. Of 160 videos with EF 40 or below, 119 were predicted 40 or below and 41 were missed.
- One likely reason is that low-EF cases are much less common in the data (not tested).
- Data comes from a single center, with no external or clinical validation.

## Run
```
pip install -r requirements.txt
python step1_explore.py  --data_dir EchoNet-Dynamic
python step2_data.py     --data_dir EchoNet-Dynamic
python step3_model.py    --data_dir EchoNet-Dynamic
python step4_train.py    --data_dir EchoNet-Dynamic --out runs/full --epochs 32 --batch_size 16
python step5_evaluate.py --data_dir EchoNet-Dynamic --weights runs/full/best.pt
```

The dataset and trained weights are not included. Request the data from Stanford AIMI.
