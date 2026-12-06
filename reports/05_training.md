# Урок 5. Обучение модели на расширенных наблюдениях

## Архитектура
`BCPolicy` поддерживает image, proprio и both. ResNet-18 формирует 512 визуальных признаков. Для проприо вычисляются mean и population std (unbiased=False) только по train; нормализация `(p - mean) / (std + 1e-6)`. Статистики сохраняются как buffers в state_dict. MLP преобразует 16→64→64, identity передаёт 16 нормализованных чисел напрямую. Доступные признаки конкатенируются, декодер — Linear(вход,256), ReLU, Linear(256,128), ReLU, Linear(128,8), Tanh.

| Режим | Вход декодера |
|---|---:|
| image | 512 |
| proprio MLP | 64 |
| both MLP | 576 |
| both identity | 528 |

`EpisodeDataset` возвращает словарь action и нужные ключи image/proprio. Изображение уже CHW float32 в диапазоне [0,1]. Обучение — Adam, MSE, 100 эпох, batch 64, lr 1e-4, seed по умолчанию 42. Checkpoint содержит веса, режим наблюдений и тип энкодера. Для выбора лучшей модели используется минимальный eval loss.

## Запуск
```bash
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_image --obs_mode image --proprio_encoder_type mlp --epochs 100 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_mlp --obs_mode both --proprio_encoder_type mlp --epochs 100 --batch_size 64 --lr 1e-4
```

| Метрика | bc_image | bc_both_mlp |
|---|---:|---:|
| Initial train loss | 0.1361 | 0.1262 |
| Initial eval loss | 0.0797 | 0.0697 |
| Final train loss | 0.001707 | 0.001255 |
| Final eval loss | 0.034184 | 0.022652 |
| Best eval loss | 0.033712 | 0.022204 |
| Best epoch | 95 | 96 |

Best eval loss снизился на 34.14%. Мультимодальная модель показывает меньшую ошибку на протяжении обучения. Разрыв train/eval у обеих моделей указывает на ограниченную обобщающую способность; rollout требуется для проверки поведения.

На этом этапе прошли 16 тестов (14 предупреждений совместимости NumPy/LeRobot).

## Вывод
Проприоцепция улучшила предсказание действий эксперта на валидации при фиксированных данных и параметрах.
