"""
Experiment 1: Main Method - Projet Apprentissage Profond
Author: Harshit Kale
Created on: Mer. 4 Nov 2026 17:58

"""

import argparse
from pathlib import Path

from multiLayerPerceptron import mlp_model, train_mlp, test_mlp
from data_processing import dataProcessor
import matplotlib.pyplot as plt
from cnn import cnn_model, train_cnn, test_cnn
import torch


def select_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(device)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def main():
    default_data_path = (
        Path(__file__).resolve().parent / "6G_ChanEst_Dataset_10k_Samples.h5"
    )
    parser = argparse.ArgumentParser(
        description="Train and compare MLP and CNN channel estimators."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=default_data_path,
        help="Path to the ChanEst HDF5 dataset "
        f"(default: {default_data_path})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Training and test batch size"
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for reproducible data splitting"
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(
            f"Dataset file not found: {args.data}. "
            "Place it next to main.py or pass its location with --data."
        )
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")
    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero.")

    torch.manual_seed(args.seed)
    device = select_device()

    dp = dataProcessor(args.data)
    X, Y = dp.extractData()
    train_dataloader, test_dataloader = dp.splitData(
        X, Y, args.batch_size, seed=args.seed
    )

    input_size = X[0].numel()
    output_size = Y[0].numel()
    hidden_size = 512

    mlp_estimator = mlp_model(input_size, hidden_size, output_size).to(device)
    cnn_estimator = cnn_model().to(device)

    loss = "mse_loss"
    optimizer = "Adam"
    learning_rate = 0.001

    mlp_trainer = train_mlp(
        train_dataloader, mlp_estimator, loss, optimizer, args.epochs, learning_rate
    )
    cnn_trainer = train_cnn(
        train_dataloader, cnn_estimator, loss, optimizer, args.epochs, learning_rate
    )

    print("\nTraining MLP")
    epochs_mlp, loss_mlp = mlp_trainer.train(device)
    print("\nTraining CNN")
    epochs_cnn, loss_cnn = cnn_trainer.train(device)

    mlp_evaluator = test_mlp(test_dataloader, mlp_estimator)
    mlp_mse = mlp_evaluator.evaluate(device)
    mlp_nmse = mlp_evaluator.nmse(device)

    cnn_evaluator = test_cnn(test_dataloader, cnn_estimator)
    cnn_mse = cnn_evaluator.evaluate(device)
    cnn_nmse = cnn_evaluator.nmse(device)

    print("\nTest results:")
    print(f"MLP — MSE: {mlp_mse:.6f}, NMSE: {mlp_nmse:.3f} dB")
    print(f"CNN — MSE: {cnn_mse:.6f}, NMSE: {cnn_nmse:.3f} dB")

    plt.plot(epochs_mlp, loss_mlp, label="MLP")
    plt.plot(epochs_cnn, loss_cnn, label="CNN")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Training loss: MLP vs CNN")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


