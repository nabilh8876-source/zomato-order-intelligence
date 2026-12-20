

<!-- task17_model:start -->
- Input features after the Stage 2 preprocessing: 34
- Layers: Linear(inputs, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)
- The output layer gives one logit, with no batch norm and no ReLU after it. Linear weights use He (Kaiming) initialisation, biases start at 0.
- Parameters by formula: linear (34x64+64) + (64x32+32) + (32x1+1) = 4353, plus batch-norm scale and shift 2x(64+32) = 192, total 4545
- Parameters by `sum(p.numel() for p in model.parameters())`: 4545 (assert equal: passed)
<!-- task17_model:end -->


<!-- task18_loss:start -->
- Loss: `BCEWithLogitsLoss` (sigmoid and binary cross-entropy in one step) with pos_weight = negatives / positives in the training part = 14.277, so a missed cancellation weighs about that many times more.
- Optimiser: Adam, learning rate 0.001.
- Scheduler: ReduceLROnPlateau on validation PR-AUC (halves the rate after 3 epochs without improvement).
<!-- task18_loss:end -->


<!-- task19_training:start -->
- Training part 7654 orders, validation 1914 orders (20 percent, stratified, seed 42).
- DataLoader: mini-batches of 256, shuffled every epoch. Each batch: zero gradients, forward pass, loss, backward pass, optimiser step. Validation runs in eval mode inside `torch.no_grad()`.
<!-- task19_training:end -->


<!-- task20_epochs:start -->
|   epoch |   train_loss |   val_loss |   val_pr_auc |   learning_rate | note                                      |
|--------:|-------------:|-----------:|-------------:|----------------:|:------------------------------------------|
|       1 |       1.3711 |     1.2694 |       0.1304 |          0.001  | best so far, saved                        |
|       2 |       1.2071 |     1.201  |       0.1599 |          0.001  | best so far, saved                        |
|       3 |       1.1471 |     1.1714 |       0.1734 |          0.001  | best so far, saved                        |
|       4 |       1.1114 |     1.1479 |       0.1878 |          0.001  | best so far, saved                        |
|       5 |       1.0796 |     1.1434 |       0.1908 |          0.001  | best so far, saved                        |
|       6 |       1.0596 |     1.1289 |       0.2086 |          0.001  | best so far, saved                        |
|       7 |       1.0394 |     1.1307 |       0.2049 |          0.001  |                                           |
|       8 |       1.0169 |     1.1323 |       0.2095 |          0.001  | best so far, saved                        |
|       9 |       1.0007 |     1.1315 |       0.2128 |          0.001  | best so far, saved                        |
|      10 |       0.9842 |     1.1369 |       0.2106 |          0.001  |                                           |
|      11 |       0.9771 |     1.1328 |       0.217  |          0.001  | best so far, saved                        |
|      12 |       0.9554 |     1.1512 |       0.2125 |          0.001  |                                           |
|      13 |       0.9483 |     1.1523 |       0.2184 |          0.001  | best so far, saved                        |
|      14 |       0.9317 |     1.1544 |       0.2183 |          0.001  |                                           |
|      15 |       0.9152 |     1.1647 |       0.2054 |          0.001  |                                           |
|      16 |       0.9095 |     1.1733 |       0.2196 |          0.001  | best so far, saved                        |
|      17 |       0.8888 |     1.1803 |       0.2198 |          0.001  | best so far, saved                        |
|      18 |       0.8778 |     1.194  |       0.215  |          0.001  |                                           |
|      19 |       0.8662 |     1.202  |       0.2211 |          0.001  | best so far, saved                        |
|      20 |       0.8506 |     1.225  |       0.1954 |          0.001  |                                           |
|      21 |       0.8401 |     1.2451 |       0.2017 |          0.001  |                                           |
|      22 |       0.8282 |     1.2362 |       0.2032 |          0.001  |                                           |
|      23 |       0.8174 |     1.2635 |       0.2124 |          0.001  |                                           |
|      24 |       0.796  |     1.2646 |       0.2019 |          0.0005 |                                           |
|      25 |       0.7901 |     1.2769 |       0.2043 |          0.0005 |                                           |
|      26 |       0.7859 |     1.2716 |       0.2099 |          0.0005 |                                           |
|      27 |       0.7762 |     1.2864 |       0.2053 |          0.0005 | early stop (8 epochs without improvement) |

- Best epoch 19, validation PR-AUC 0.2211. Early stopping triggered at epoch 27.
- Best weights saved to `models/cancel_mlp.pt`, reloaded into a new model: largest validation logit difference 0.00e+00 (assert within 1e-6: passed).
<!-- task20_epochs:end -->


<!-- task21_comparison:start -->
| model                  |   threshold | threshold_chosen_on   |   pr_auc |   recall |   precision |   cost_inr_per_1000 |
|:-----------------------|------------:|:----------------------|---------:|---------:|------------:|--------------------:|
| random_forest_balanced |        0.55 | training out-of-fold  |   0.2454 |   0.4904 |      0.1959 |             5994.98 |
| neural_network_mlp     |        0.61 | validation set        |   0.2078 |   0.4841 |      0.1708 |             6377.51 |

- Same test set (2392 orders) for both. Flagging nobody would cost 7876.25 INR per 1,000 orders.
<!-- task21_comparison:end -->

## Recommendation: which model to serve
We should serve the balanced random forest, not the neural network. On the same 2,392 test orders the forest is better on all four measures: PR-AUC 0.2454 vs 0.2078, recall 0.4904 vs 0.4841, precision 0.1959 vs 0.1708, and cost 5,994.98 INR per 1,000 orders vs 6,377.51, a saving of 382.53 INR per 1,000 orders (and 1,881.27 INR against flagging nobody at 7,876.25).
The forest is also easier to trust and to run. SHAP shows which features drive each prediction, while the network is a black box and needs PyTorch installed and maintained just to serve it. The network does not earn a place next to the tree model.

