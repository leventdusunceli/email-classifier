# Results

980 training, 420 test, 38 out-of-style emails. Test emails with a near-copy in training: 0.0%.

## Summary

| model | accuracy | 95% interval | macro-F1 | OOD accuracy | OOD macro-F1 | sec/email |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LogReg | 0.655 | 0.610 to 0.702 | 0.624 | 0.842 | 0.828 | 0.001 |
| DistilBERT (fine-tuned) | 0.705 | 0.660 to 0.750 | 0.699 | 0.658 | 0.569 | 0.059 |
| Qwen2.5-0.5B (prompted) | 0.410 | 0.362 to 0.455 | 0.357 | 0.395 | 0.325 | 2.137 |

DistilBERT (fine-tuned) minus TF-IDF + LogReg on the same emails: +0.050 accuracy, 95% interval -0.002 to 0.100.

## Recall per category (test)

| label | TF-IDF + LogReg | DistilBERT (fine-tuned) | Qwen2.5-0.5B (prompted) |
| --- | --- | --- | --- |
| advice_application | 0.79 | 0.51 | 0.91 |
| cancellation_refund | 0.63 | 0.74 | 0.52 |
| claims_benefits | 0.79 | 0.77 | 0.26 |
| other | 0.26 | 0.56 | 0.06 |
| partner_broker | 0.47 | 0.47 | 0.27 |
| payment_dunning | 0.6 | 0.81 | 0.46 |
| policy_service | 0.73 | 0.69 | 0.56 |
| portal_app | 0.53 | 0.8 | 0.27 |
| spam | 0.79 | 0.95 | 0.03 |

## Accuracy on subsets (test)

| subset | TF-IDF + LogReg | DistilBERT (fine-tuned) | Qwen2.5-0.5B (prompted) |
| --- | --- | --- | --- |
| first batch (v1) | 0.861 | 0.808 | 0.424 |
| guide batch | 0.539 | 0.647 | 0.401 |
| de | 0.726 | 0.7 | 0.332 |
| en | 0.66 | 0.748 | 0.503 |
| other | 0.211 | 0.553 | 0.474 |
| single topic | 0.645 | 0.719 | 0.418 |
| two topics / boundary | 0.722 | 0.611 | 0.352 |

## Routing: what a confidence threshold buys

| model | threshold | auto-routed | accuracy of auto-routed |
| --- | --- | --- | --- |
| TF-IDF + LogReg | 0.4 | 70% | 0.788 |
| TF-IDF + LogReg | 0.6 | 45% | 0.885 |
| TF-IDF + LogReg | 0.8 | 24% | 0.980 |
| DistilBERT (fine-tuned) | 0.4 | 97% | 0.709 |
| DistilBERT (fine-tuned) | 0.6 | 83% | 0.756 |
| DistilBERT (fine-tuned) | 0.8 | 67% | 0.823 |
| Qwen2.5-0.5B (prompted) | 0.4 | 84% | 0.456 |
| Qwen2.5-0.5B (prompted) | 0.6 | 43% | 0.589 |
| Qwen2.5-0.5B (prompted) | 0.8 | 16% | 0.681 |
| TF-IDF and DistilBERT agree | 0.0 | 61% | 0.887 |
| TF-IDF and DistilBERT agree | 0.6 | 58% | 0.901 |

## Confusion matrices (test; rows = truth, columns = prediction, first three letters)

### TF-IDF + LogReg

```
pred                 adv  can  cla  oth  par  pay  pol  por  spa
label                                                           
advice_application    45    2    2    0    2    0    3    2    1
cancellation_refund    2   29    1    0    0    1    9    3    1
claims_benefits        3    4   55    2    1    2    2    1    0
other                  5    4    5    9    0    1    6    0    4
partner_broker         8    0    0    2   14    1    2    2    1
payment_dunning        1    2    7    0    1   31    6    2    2
policy_service         3    5    5    2    0    1   45    0    1
portal_app             0    4    2    1    0    2    2   16    3
spam                   2    0    0    2    1    3    0    0   31
```

### DistilBERT (fine-tuned)

```
pred                 adv  can  cla  oth  par  pay  pol  por  spa
label                                                           
advice_application    29    4    6    1    0    1   13    3    0
cancellation_refund    0   34    1    1    0    2    8    0    0
claims_benefits        1    5   54    4    0    3    2    1    0
other                  0    6    0   19    0    0    3    5    1
partner_broker         2    0    0    6   14    0    4    2    2
payment_dunning        1    5    0    2    0   42    1    0    1
policy_service         1   10    3    1    0    4   43    0    0
portal_app             0    1    0    2    1    2    0   24    0
spam                   0    0    0    2    0    0    0    0   37
```

### Qwen2.5-0.5B (prompted)

```
pred                 adv  can  cla  oth  par  pay  pol  por  spa
label                                                           
advice_application    52    1    1    0    0    1    2    0    0
cancellation_refund    7   24    3    0    0    6    6    0    0
claims_benefits       32    6   18    0    0    8    6    0    0
other                 18    3    2    2    1    4    4    0    0
partner_broker        12    1    0    1    8    1    6    1    0
payment_dunning       10    4    3    0    0   24   11    0    0
policy_service        21    3    2    0    0    1   35    0    0
portal_app             6    1    0    1    0    4   10    8    0
spam                  26    2    2    0    1    3    3    1    1
```
