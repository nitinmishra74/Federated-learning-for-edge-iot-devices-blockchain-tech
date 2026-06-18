import torch
import torch.nn as nn
import torch.optim as optim

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.fc2(x)
        return x


class Client:
    def __init__(self, client_id, X_train, y_train):

        self.client_id = client_id

        self.X_train = torch.tensor(X_train, dtype=torch.float32)
        self.y_train = torch.tensor(y_train, dtype=torch.long)

        self.model = Net()

        self.loss_fn = nn.CrossEntropyLoss()

        self.optimizer = optim.Rprop(
            self.model.parameters(),
            lr=0.01
        )

    def train(self):

        self.model.train()

        for _ in range(1):   # one local epoch

            output = self.model(self.X_train)
            loss = self.loss_fn(output, self.y_train)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def get_weights(self):
        return self.model.state_dict()

    def set_weights(self, weights):
        self.model.load_state_dict(weights)

    def test(self, X_test, y_test):

        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_test = torch.tensor(y_test, dtype=torch.long)

        self.model.eval()

        with torch.no_grad():
            output = self.model(X_test)
            pred = torch.argmax(output, dim=1)
            acc = (pred == y_test).float().mean()

        return acc.item()