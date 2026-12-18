
# Convolutional Neural Network Module

import copy
import numpy as np
import torch
import torch.nn as nn


class cnn_model(nn.Module):

    def __init__(
        self,
        num_layers=3,
        num_filters=32,
        dropout_rate=0.2
    ):
        super(cnn_model, self).__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        if num_filters < 1:
            raise ValueError("num_filters must be at least 1")

        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be between 0 and 1")

        layers = []

        input_channels = 2

        # Hidden convolutional layers
        for _ in range(num_layers):

            layers.append(
                nn.Conv2d(
                    input_channels,
                    num_filters,
                    kernel_size=3,
                    padding=1
                )
            )

            layers.append(nn.ReLU())

            if dropout_rate > 0:
                layers.append(nn.Dropout2d(dropout_rate))

            input_channels = num_filters

        # Output layer: always produces 2 channels
        layers.append(
            nn.Conv2d(
                input_channels,
                2,
                kernel_size=3,
                padding=1
            )
        )

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class train_cnn:

    def __init__(
        self,
        train_dataloader,
        val_dataloader,
        model,
        loss,
        optimizer,
        num_epochs,
        lr,
        save_path="best_cnn.pth"
    ):

        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.lr = lr
        self.save_path = save_path

    def getLoss(self, loss_type):

        if loss_type == "mse_loss":
            return nn.MSELoss()

        elif loss_type == "L1":
            return nn.L1Loss()

        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")

    def getOptimizer(self, optimizer_type):

        if optimizer_type == "Adam":
            return torch.optim.Adam(
                self.model.parameters(), lr=self.lr
            )

        elif optimizer_type == "sgd":
            return torch.optim.SGD(
                self.model.parameters(), lr=self.lr
            )

        else:
            raise ValueError(
                f"Unsupported optimizer type: {optimizer_type}"
            )

    def train(self, device):

        criterion = self.getLoss(self.loss)
        optimizer = self.getOptimizer(self.optimizer)

        epochs = []
        train_losses = []
        val_losses = []

        best_val_loss = float("inf")
        best_epoch = 0
        best_model_state = None

        for epoch in range(self.num_epochs):

            # Training phase
            self.model.train()

            train_total_loss = 0.0
            train_total_samples = 0

            for X_batch, Y_batch in self.train_dataloader:

                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)

                optimizer.zero_grad()

                outputs = self.model(X_batch)
                loss_value = criterion(outputs, Y_batch)

                loss_value.backward()
                optimizer.step()

                batch_size = X_batch.size(0)

                train_total_loss += loss_value.item() * batch_size
                train_total_samples += batch_size

            train_loss = train_total_loss / train_total_samples

            # Validation phase
            self.model.eval()

            val_total_loss = 0.0
            val_total_samples = 0

            with torch.no_grad():

                for X_batch, Y_batch in self.val_dataloader:

                    X_batch = X_batch.to(device)
                    Y_batch = Y_batch.to(device)

                    outputs = self.model(X_batch)
                    loss_value = criterion(outputs, Y_batch)

                    batch_size = X_batch.size(0)

                    val_total_loss += loss_value.item() * batch_size
                    val_total_samples += batch_size

            val_loss = val_total_loss / val_total_samples

            epochs.append(epoch + 1)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(
                f"Epoch [{epoch + 1}/{self.num_epochs}] "
                f"Train Loss: {train_loss:.6f} "
                f"Validation Loss: {val_loss:.6f}"
            )

            # Save the best model according to validation loss
            if val_loss < best_val_loss:

                best_val_loss = val_loss
                best_epoch = epoch + 1

                best_model_state = copy.deepcopy(
                    self.model.state_dict()
                )

                torch.save(best_model_state, self.save_path)

        # Restore the best model
        self.model.load_state_dict(best_model_state)

        print(f"\nBest CNN epoch: {best_epoch}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Best model saved to: {self.save_path}")

        return epochs, train_losses, val_losses, best_epoch


class test_cnn:

    def __init__(self, test_dataloader, model, scale=1.0):

        self.test_dataloader = test_dataloader
        self.model = model
        self.scale = scale

    def evaluate(self, device):

        self.model.eval()

        total_squared_error = 0.0
        total_elements = 0

        with torch.no_grad():

            for X_batch, Y_batch in self.test_dataloader:

                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)

                outputs = self.model(X_batch)

                # Convert normalized values to original scale
                outputs = outputs * self.scale
                Y_batch = Y_batch * self.scale

                total_squared_error += torch.sum(
                    (outputs - Y_batch) ** 2
                ).item()

                total_elements += Y_batch.numel()

        return total_squared_error / total_elements

    def nmse(self, device):

        self.model.eval()

        numerator = 0.0
        denominator = 0.0

        with torch.no_grad():

            for X_batch, Y_batch in self.test_dataloader:

                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)

                outputs = self.model(X_batch)

                numerator += torch.sum(
                    (outputs - Y_batch) ** 2
                ).item()

                denominator += torch.sum(
                    Y_batch ** 2
                ).item()

        nmse = numerator / denominator

        return 10 * np.log10(nmse)
