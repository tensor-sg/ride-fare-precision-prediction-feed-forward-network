# ride-fare-precision-prediction-feed-forward-network
PyTorch feed-forward network (MLP) for upfront ride-fare regression using entity embeddings for zones, time, and tier plus scaled continuous trip/demand features. Features residual LayerNorm + SiLU blocks, log-fare targets with Huber loss for outlier robustness, time-based splits, and MAE/RMSE/within-5% fare accuracy evaluation.
