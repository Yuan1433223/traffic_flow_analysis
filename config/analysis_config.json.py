# config/analysis_config.json
{
    "time_segments": 4,
    "clustering_methods": ["kmeans", "dbscan", "gmm"],
    "prediction_horizon": 12,
    "cruising_threshold": 0.7,
    "visualization_style": "plotly",
    "save_models": true,
    "save_results": true,
    "model_config": {
        "cnn_lstm": {
            "hidden_dim": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "conv_channels": [64, 128],
            "kernel_size": 3
        },
        "reinforcement_learning": {
            "state_dim": 12,
            "action_dim": 4,
            "learning_rate": 0.001,
            "epsilon_decay": 0.995
        }
    }
}
