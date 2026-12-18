
"""
Main file: MLP and CNN experiments
Channel Estimation under Distribution Shift
"""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from data_processing import dataProcessor
from multiLayerPerceptron import mlp_model, train_mlp, test_mlp
from cnn import cnn_model, train_cnn, test_cnn


def main():

    # --------------------------------------------------
    # 1. Read command-line arguments
    # --------------------------------------------------

    parser = argparse.ArgumentParser()

    script_dir = Path(__file__).resolve().parent

    parser.add_argument(
        "--data",
        type=Path,
        default=script_dir / "6G_ChanEst_Dataset_10k_Samples.h5"
    )

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)

    # MLP parameters
    parser.add_argument("--mlp-layers", type=int, default=3)
    parser.add_argument("--mlp-hidden-size", type=int, default=32)
    parser.add_argument("--mlp-dropout", type=float, default=0.2)

    # CNN parameters
    parser.add_argument("--cnn-layers", type=int, default=3)
    parser.add_argument("--cnn-filters", type=int, default=32)
    parser.add_argument("--cnn-dropout", type=float, default=0.2)

    args = parser.parse_args()

    # --------------------------------------------------
    # 2. Set random seed
    # --------------------------------------------------

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --------------------------------------------------
    # 3. Select device
    # --------------------------------------------------

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # --------------------------------------------------
    # 4. Load normalization scale
    # --------------------------------------------------

    scale_path = args.data.parent / "scaling_factor.npy"

    if not scale_path.exists():
        raise FileNotFoundError(
            f"Normalization file not found: {scale_path}"
        )

    scale = float(np.load(scale_path))

    print("Normalization scale:", scale)

    # --------------------------------------------------
    # 5. Load dataset and create dataloaders
    # --------------------------------------------------

    dp = dataProcessor(args.data)

    X, Y = dp.extractData()

    (
        train_dataloader,
        val_dataloader,
        id_test_dataloader,
        ood_test_dataloader
    ) = dp.splitData(
        X,
        Y,
        args.batch_size,
        seed=args.seed
    )

    # --------------------------------------------------
    # 6. Define input and output dimensions
    # --------------------------------------------------

    input_size = 2 * 14 * 612
    output_size = 2 * 14 * 612

    # Create output directory
    output_dir = script_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 7. Create MLP model
    # --------------------------------------------------

    print("\n========== MLP MODEL ==========")

    model_mlp = mlp_model(
        input_size=input_size,
        hidden_size=args.mlp_hidden_size,
        output_size=output_size,
        num_layers=args.mlp_layers,
        dropout_rate=args.mlp_dropout
    ).to(device)

    print(model_mlp)

    # Train MLP
    mlp_trainer = train_mlp(
        train_dataloader,
        val_dataloader,
        model_mlp,
        "mse_loss",
        "Adam",
        args.epochs,
        args.lr,
        save_path=str(output_dir / "best_mlp.pth")
    )

    mlp_epochs, mlp_train_losses, mlp_val_losses, mlp_best_epoch = (
        mlp_trainer.train(device)
    )

    # --------------------------------------------------
    # 8. Create CNN model
    # --------------------------------------------------

    print("\n========== CNN MODEL ==========")

    model_cnn = cnn_model(
        num_layers=args.cnn_layers,
        num_filters=args.cnn_filters,
        dropout_rate=args.cnn_dropout
    ).to(device)

    print(model_cnn)

    # Train CNN
    cnn_trainer = train_cnn(
        train_dataloader,
        val_dataloader,
        model_cnn,
        "mse_loss",
        "Adam",
        args.epochs,
        args.lr,
        save_path=str(output_dir / "best_cnn.pth")
    )

    cnn_epochs, cnn_train_losses, cnn_val_losses, cnn_best_epoch = (
        cnn_trainer.train(device)
    )

    # --------------------------------------------------
    # 9. Evaluate models on ID Test and OOD Test
    # --------------------------------------------------

    print("\n========== FINAL EVALUATION ==========")

    # MLP evaluation
    mlp_id_test = test_mlp(
        id_test_dataloader, model_mlp, scale
    )

    mlp_ood_test = test_mlp(
        ood_test_dataloader, model_mlp, scale
    )

    mlp_id_mse = mlp_id_test.evaluate(device)
    mlp_id_nmse = mlp_id_test.nmse(device)

    mlp_ood_mse = mlp_ood_test.evaluate(device)
    mlp_ood_nmse = mlp_ood_test.nmse(device)

    # CNN evaluation
    cnn_id_test = test_cnn(
        id_test_dataloader, model_cnn, scale
    )

    cnn_ood_test = test_cnn(
        ood_test_dataloader, model_cnn, scale
    )

    cnn_id_mse = cnn_id_test.evaluate(device)
    cnn_id_nmse = cnn_id_test.nmse(device)

    cnn_ood_mse = cnn_ood_test.evaluate(device)
    cnn_ood_nmse = cnn_ood_test.nmse(device)

    # --------------------------------------------------
    # 10. Display results
    # --------------------------------------------------

    print("\n========== RESULTS ==========")

    print("\nMLP:")
    print(f"Best epoch: {mlp_best_epoch}")
    print(f"ID Test MSE: {mlp_id_mse:.6f}")
    print(f"ID Test NMSE: {mlp_id_nmse:.3f} dB")
    print(f"OOD Test MSE: {mlp_ood_mse:.6f}")
    print(f"OOD Test NMSE: {mlp_ood_nmse:.3f} dB")

    print("\nCNN:")
    print(f"Best epoch: {cnn_best_epoch}")
    print(f"ID Test MSE: {cnn_id_mse:.6f}")
    print(f"ID Test NMSE: {cnn_id_nmse:.3f} dB")
    print(f"OOD Test MSE: {cnn_ood_mse:.6f}")
    print(f"OOD Test NMSE: {cnn_ood_nmse:.3f} dB")

    # --------------------------------------------------
    # 11. Save training and validation loss curves
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        mlp_epochs,
        mlp_train_losses,
        label="MLP Training Loss"
    )

    plt.plot(
        mlp_epochs,
        mlp_val_losses,
        label="MLP Validation Loss"
    )

    plt.plot(
        cnn_epochs,
        cnn_train_losses,
        label="CNN Training Loss"
    )

    plt.plot(
        cnn_epochs,
        cnn_val_losses,
        label="CNN Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        output_dir / "training_validation_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(
        "\nLoss plot saved to:",
        output_dir / "training_validation_loss.png"
    )


if __name__ == "__main__":
    main()
