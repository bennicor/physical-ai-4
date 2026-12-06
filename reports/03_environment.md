# Урок 3. Добавление проприоцепции в среду

## Реализация
В `PandaPickCubeEnv` добавлены `get_proprio()` и свойство `proprio_dim`. Из `qpos` берутся первые 9 координат (7 суставов руки и 2 пальца), из `qvel` — первые 7 скоростей руки. Вектор возвращается как отдельный массив float32 длиной 16. Изображение, reset/step и privileged state эксперта сохраняют прежний контракт.

```python
def get_proprio(self):
    joint_pos = self.data.qpos[:NUM_ARM_JOINTS + NUM_FINGERS].copy()
    joint_vel = self.data.qvel[:NUM_ARM_JOINTS].copy()
    return np.concatenate([joint_pos, joint_vel]).astype(np.float32)

@property
def proprio_dim(self):
    return NUM_ARM_JOINTS + NUM_FINGERS + NUM_ARM_JOINTS
```

## Проверка
После reset(seed=0): shape (16,), proprio_dim 16, dtype float32, min/max −1.571/1.571. Положения: `[0, 0, 0, -1.571, 0, 1.571, -0.785, 0.04, 0.04]`; скорости нулевые. После 10 случайных действий (генератор seed 42, диапазон −0.3…0.3) положения изменились, скорости стали `[0.082, -0.053, -0.107, -0.12, -0.066, 0.036, 0.082]`.

Проверки формы, типа, конечности значений и динамики прошли. Оба теста `test_env_proprio.py` прошли, включая проверку возврата копии.


## Вывод
Среда предоставляет новый сенсорный канал отдельно от изображения; значения соответствуют состоянию суставов и обновляются при движении.
