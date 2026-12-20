# M5 walkthrough: walk-forward accuracy and AUC

M5 scores both models out of sample. Each fold trains on every pinned day before the test
day and scores only that test day. January is training-only. There are 11 test days and
949,939 scored rows.

The majority baseline predicts the most common training label. It does not look at the test
day's labels.

Pooled accuracy and AUC are computed on the concatenated out-of-sample predictions, not by
averaging the daily scores.

## Measured walk-forward scores

From `uv run mlsignal-walkforward`:

| Test day | Majority | Logistic acc | Logistic AUC | MLP acc | MLP AUC |
|---|---:|---:|---:|---:|---:|
| 2024-02-01 | 0.43290720025938534 | 0.5271196646517984 | 0.6618723349873572 | 0.5271775631672804 | 0.6621493248561112 |
| 2024-03-01 | 0.4762268695430649 | 0.474489914078603 | 0.6281103125711355 | 0.5242015794715024 | 0.6178851648243666 |
| 2024-04-01 | 0.44804706045833 | 0.5302754843266904 | 0.6485249468647704 | 0.5277973991685677 | 0.6506987912318061 |
| 2024-05-01 | 0.4839852706176614 | 0.5302461844878298 | 0.6306503390219614 | 0.5242015794715024 | 0.6360643867756846 |
| 2024-06-01 | 0.3733643669376317 | 0.5044002871766368 | 0.6827048630952368 | 0.5233446814423678 | 0.6980609651335593 |
| 2024-07-01 | 0.42657310266564763 | 0.5139072234187916 | 0.6730639188700032 | 0.5162694828504597 | 0.6798618449550293 |
| 2024-08-01 | 0.47640662814530044 | 0.5398626663115599 | 0.6379195868853337 | 0.5394805405342813 | 0.6442748624362886 |
| 2024-09-01 | 0.44716181477106925 | 0.5315662706408207 | 0.6538163730664023 | 0.5276870701035226 | 0.6602436197598344 |
| 2024-10-01 | 0.45324115889668587 | 0.5186780610945135 | 0.6597922549508689 | 0.5191644086245628 | 0.6684987674662923 |
| 2024-11-01 | 0.44595752564904234 | 0.5229509715370898 | 0.658135585764743 | 0.5209245234952176 | 0.6663589819069121 |
| 2024-12-01 | 0.45958151437603495 | 0.5328338679234359 | 0.6344248492541529 | 0.5323475260250814 | 0.6395289994150062 |

Pooled:

| Model | Accuracy | Macro AUC |
|---|---:|---:|
| Majority | 0.4475866345102159 | |
| Logistic | 0.520575531692035 | 0.6531059662462868 |
| MLP | 0.5256905969751742 | 0.665393689470024 |

Both models beat the pooled majority baseline. The MLP is ahead on pooled accuracy and AUC.
On 2024-03-01, logistic accuracy 0.474489914078603 is below that day's majority accuracy
0.4762268695430649. The MLP is above the majority on every test day. On 2024-03-01 the MLP
AUC is below the logistic AUC even though its accuracy is higher.

The July fold matches the M4 development scores, because that fold trains on January through
June. Those M4 numbers were not a separate experiment.

Predictions are written to `data/oos/`, which is git-ignored. M6 reads them.

## Run

```bash
uv run mlsignal-walkforward
uv run pytest tests/test_walkforward.py
```
