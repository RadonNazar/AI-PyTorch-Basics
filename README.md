# Основи нейронних мереж та PyTorch

Усі практичні частини з теми виконані в одному Python-файлі:

```bash
pytorch_basics_homework.py
```

## Запуск

Для стабільної роботи PyTorch використовується Python 3.10:

```bash
/Library/Frameworks/Python.framework/Versions/3.10/bin/python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pytorch_basics_homework.py
```

## Що реалізовано

- робота з тензорами та `Autograd`;
- одношаровий персептрон для бінарної класифікації;
- багатошаровий персептрон `MLP` через `torch.nn.Sequential`;
- пряме поширення, зворотне поширення помилки та оптимізація;
- приклади `BCELoss` і `CrossEntropyLoss`;
- порівняння `SGD` та `Adam`;
- збереження графіків втрат, точності та decision boundary.
