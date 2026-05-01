import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


RANDOM_STATE = 42


def print_section(title):
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)


def set_seed():
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def tensor_and_autograd_demo():
    print_section('1. Тензори та Autograd у PyTorch')

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x ** 2).sum()
    y.backward()

    print('Тензор x:')
    print(x)
    print('\nФункція y = sum(x^2):')
    print(y.item())
    print('\nГрадієнти dy/dx:')
    print(x.grad)

    logits = torch.tensor([[1.8, 0.2, -0.4], [0.1, 2.2, 0.3]])
    targets = torch.tensor([0, 1])
    cross_entropy = nn.CrossEntropyLoss()
    ce_loss = cross_entropy(logits, targets)
    print(f'\nПриклад CrossEntropyLoss: {ce_loss.item():.4f}')


def prepare_tensor_data(x, y, test_size=0.2):
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

    return x_train_tensor, x_test_tensor, y_train_tensor, y_test_tensor, scaler


def calculate_binary_accuracy(model, x_tensor, y_tensor):
    model.eval()
    with torch.no_grad():
        probabilities = model(x_tensor)
        predictions = (probabilities >= 0.5).float()
        return accuracy_score(y_tensor.numpy(), predictions.numpy())


def train_binary_model(model, optimizer, x_train, y_train, x_test, y_test, epochs):
    loss_function = nn.BCELoss()
    losses = []
    accuracies = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        probabilities = model(x_train)
        loss = loss_function(probabilities, y_train)
        loss.backward()
        optimizer.step()

        accuracy = calculate_binary_accuracy(model, x_test, y_test)
        losses.append(loss.item())
        accuracies.append(accuracy)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f'Епоха {epoch:03d}/{epochs} | Loss: {loss.item():.4f} | Accuracy: {accuracy:.4f}')

    return losses, accuracies


def single_layer_perceptron_demo():
    print_section('2. Одношаровий персептрон')

    x, y = make_blobs(
        n_samples=240,
        centers=2,
        cluster_std=1.25,
        random_state=RANDOM_STATE,
    )
    x_train, x_test, y_train, y_test, _ = prepare_tensor_data(x, y)

    model = nn.Sequential(
        nn.Linear(2, 1),
        nn.Sigmoid(),
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    print(model)
    print('\nНавчання персептрона через BCELoss + Gradient Descent:')
    losses, accuracies = train_binary_model(
        model,
        optimizer,
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=60,
    )

    print(f'\nФінальна точність персептрона: {accuracies[-1]:.4f}')
    return losses, accuracies


def build_mlp():
    return nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
        nn.Sigmoid(),
    )


def mlp_demo():
    print_section('3. Багатошаровий персептрон MLP')

    x, y = make_moons(
        n_samples=400,
        noise=0.24,
        random_state=RANDOM_STATE,
    )
    x_train, x_test, y_train, y_test, scaler = prepare_tensor_data(x, y)

    sgd_model = build_mlp()
    adam_model = build_mlp()

    print('Архітектура MLP:')
    print(adam_model)

    print('\nНавчання MLP з SGD:')
    sgd_losses, sgd_accuracies = train_binary_model(
        sgd_model,
        torch.optim.SGD(sgd_model.parameters(), lr=0.05),
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=100,
    )

    print('\nНавчання MLP з Adam:')
    adam_losses, adam_accuracies = train_binary_model(
        adam_model,
        torch.optim.Adam(adam_model.parameters(), lr=0.01),
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=100,
    )

    summary = pd.DataFrame([
        {
            'Модель': 'MLP + SGD',
            'Final Loss': round(sgd_losses[-1], 4),
            'Final Accuracy': round(sgd_accuracies[-1], 4),
        },
        {
            'Модель': 'MLP + Adam',
            'Final Loss': round(adam_losses[-1], 4),
            'Final Accuracy': round(adam_accuracies[-1], 4),
        },
    ])

    print('\nПорівняння оптимізаторів:')
    print(summary.to_string(index=False))

    return {
        'x_raw': x,
        'y_raw': y,
        'scaler': scaler,
        'model': adam_model,
        'sgd_losses': sgd_losses,
        'sgd_accuracies': sgd_accuracies,
        'adam_losses': adam_losses,
        'adam_accuracies': adam_accuracies,
    }


def plot_training_curves(results):
    print_section('4. Візуалізація процесу навчання')

    epochs = list(range(1, len(results['adam_losses']) + 1))

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, results['sgd_losses'], label='SGD Loss')
    plt.plot(epochs, results['adam_losses'], label='Adam Loss')
    plt.title('MLP: Loss за епохами')
    plt.xlabel('Епоха')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('loss_pytorch_basics.png', dpi=160)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, results['sgd_accuracies'], label='SGD Accuracy')
    plt.plot(epochs, results['adam_accuracies'], label='Adam Accuracy')
    plt.title('MLP: Accuracy за епохами')
    plt.xlabel('Епоха')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('accuracy_pytorch_basics.png', dpi=160)

    plot_decision_boundary(
        results['model'],
        results['x_raw'],
        results['y_raw'],
        results['scaler'],
    )

    print('Графіки збережено:')
    print('- loss_pytorch_basics.png')
    print('- accuracy_pytorch_basics.png')
    print('- decision_boundary_pytorch_mlp.png')

    if results['adam_accuracies'][-1] >= results['adam_accuracies'][0]:
        print('\nВисновок: у процесі навчання точність MLP покращилась.')
    else:
        print('\nВисновок: якість не покращилась, модель потребує додаткового налаштування.')


def plot_decision_boundary(model, x_raw, y_raw, scaler):
    x_min, x_max = x_raw[:, 0].min() - 0.5, x_raw[:, 0].max() + 0.5
    y_min, y_max = x_raw[:, 1].min() - 0.5, x_raw[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_scaled = scaler.transform(grid)
    grid_tensor = torch.tensor(grid_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        probabilities = model(grid_tensor).numpy().reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, probabilities, levels=25, cmap='RdYlBu', alpha=0.75)
    plt.scatter(x_raw[:, 0], x_raw[:, 1], c=y_raw, cmap='coolwarm', edgecolors='black', linewidths=0.4)
    plt.title('Decision Boundary для MLP')
    plt.xlabel('Ознака 1')
    plt.ylabel('Ознака 2')
    plt.tight_layout()
    plt.savefig('decision_boundary_pytorch_mlp.png', dpi=160)


def main():
    set_seed()
    tensor_and_autograd_demo()
    single_layer_perceptron_demo()
    results = mlp_demo()
    plot_training_curves(results)
    plt.show()


if __name__ == '__main__':
    main()
