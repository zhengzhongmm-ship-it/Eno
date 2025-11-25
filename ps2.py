import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

# Use TensorDataset and DataLoader to process X_train and X_test, and define your returns as train_data, test_data, train_loader and test_loader
### BEGIN YOUR CODE HERE
train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
test_data = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
### END YOUR CODE HERE

# Assert that the length of train_loader and test_loader are as expected
assert len(train_loader) == np.ceil(len(train_data) / train_loader.batch_size), "Incorrect train_loader length"
assert len(test_loader) == np.ceil(len(test_data) / test_loader.batch_size), "Incorrect test_loader length"

# Assert that the first batch of training data has the correct size
first_batch_features, first_batch_targets = next(iter(train_loader))
assert first_batch_features.size(0) == train_loader.batch_size, "Incorrect batch size for train_loader features"
assert first_batch_targets.size(0) == train_loader.batch_size, "Incorrect batch size for train_loader targets"
