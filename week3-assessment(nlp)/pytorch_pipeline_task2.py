import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np

# 1. Load and scale breast cancer data:

data = load_breast_cancer()

X = data.data
y = data.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Create CsvDataset:

class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)

# 3. Create DataLoaders:

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

# 4. Build MLP model:

class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

# Print parameter count
params = sum(p.numel() for p in model.parameters())
print("Params:", params)

# 5. Loss and optimizer:

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_accuracy = 0
best_epoch = 0
patience = 7
counter = 0

# 6. Training loop with early stopping:

for epoch in range(40):

    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:

            outputs = model(X_batch)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    val_accuracy = correct / total

    train_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/40 "
        f"Loss: {train_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_epoch = epoch + 1
        counter = 0

        torch.save(model.state_dict(), "best_model.pth")

    else:
        counter += 1

    if counter >= patience:
        print("Early stopping")
        break


print("Best val accuracy:", round(best_accuracy, 4))
print("Best epoch:", best_epoch)

# 7. Load saved model into a new model:

new_model = MLP()
new_model.load_state_dict(
    torch.load("best_model.pth", weights_only=True)
)
new_model.eval()

# Check reloaded model accuracy
correct = 0
total = 0

with torch.no_grad():
    for X_batch, y_batch in val_loader:

        outputs = new_model(X_batch)
        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == y_batch).sum().item()
        total += y_batch.size(0)

reloaded_accuracy = correct / total

print("Reloaded model accuracy:", round(reloaded_accuracy, 4))
print(
    "Identical:",
    abs(best_accuracy - reloaded_accuracy) < 1e-9
)

# 8. Compare with Logistic Regression:

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_val)

lr_accuracy = accuracy_score(y_val, lr_predictions)

print("Logistic Regression accuracy:", round(lr_accuracy, 4))