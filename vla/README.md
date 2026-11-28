# SmolVLA для SO-ARM101

Контур VLA обучается на реальных демонстрациях захвата чайного пакетика и переноса в кружку. Модель получает положение руки, кадры `top` и `wrist` и текст задачи.

## Совместимость

Официальный LeRobot **0.7.0** поддерживает SmolVLA и SO-101. Для обучения нужен Python 3.12+, PyTorch 2.7+ и пакеты `lerobot[training,smolvla]==0.7.0`. В блокноте создаётся отдельное окружение Python 3.12. На MacBook для офлайн-проверки используйте отдельное окружение `lerobot[dataset,smolvla]==0.7.0`. При выборе MPS проверьте совместимость версии macOS. Начните с CPU, чтобы проверить загрузку и корректность выхода, затем отдельно измерьте скорость на MPS.

Источники: [релиз 0.7.0](https://github.com/huggingface/lerobot/releases/tag/v0.7.0), [зависимости этой версии](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml), [установка и CUDA](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/installation.mdx), [руководство SmolVLA](https://huggingface.co/docs/lerobot/smolvla), [веса и конфигурация модели](https://huggingface.co/lerobot/smolvla_base).

## 1. Запись демонстраций на стенде

Команда записи ниже предназначена для согласованного слота на стенде после того, как ответственный за железо подтвердит безопасное включение удержания. LeRobot подключается к приводам при запуске записи. Сохраните настройки существующего окружения. Если в нём уже установлен 0.7.0 с командой `lerobot-record`, воспользуйтесь им. Для отдельного окружения записи доступны extras `lerobot[core_scripts,feetech]==0.7.0`.

Для стандартной записи нужны откалиброванные **SO-101 Follower и SO-101 Leader**, каждый со своим портом, а также две камеры на MacBook. Параметры `--robot.id` и `--teleop.id` должны указывать существующие калибровки каждого устройства. При наличии отдельных файлов передайте их каталоги через `--robot.calibration_dir` и `--teleop.calibration_dir`. Средствами macOS разрешите терминалу доступ к камерам и ввод с клавиатуры, если система запросит разрешение. Индексы камер определите через `lerobot-find-cameras opencv` и проверьте, где верхний вид и где вид с захвата.

```bash
FOLLOWER_PORT=/dev/cu.usbmodem_FOLLOWER
LEADER_PORT=/dev/cu.usbmodem_LEADER
FOLLOWER_ID=hardaton_follower
LEADER_ID=hardaton_leader
TOP_CAMERA=0
WRIST_CAMERA=1
DATASET_ID=YOUR_ORG/hardaton-tea-pilot
DATA_ROOT="$HOME/hardaton-data/tea-pilot"

lerobot-record \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.use_degrees=true \
  --robot.cameras="{top: {type: opencv, index_or_path: ${TOP_CAMERA}, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: ${WRIST_CAMERA}, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
  --teleop.use_degrees=true \
  --dataset.repo_id="$DATASET_ID" --dataset.root="$DATA_ROOT" \
  --dataset.single_task="Pick up the tea bag and place it in the mug." \
  --dataset.num_episodes=5 --dataset.episode_time_s=15 --dataset.reset_time_s=15 \
  --dataset.fps=30 --dataset.rgb_encoder.vcodec=h264 --dataset.video=true \
  --dataset.no_stamp=true --dataset.push_to_hub=false
```

Для полного датасета задайте новый `DATASET_ID` и новый `DATA_ROOT`, измените `--dataset.num_episodes` на 40–60. Разнообразьте положения пакетика, углы и положения кружки. В полном запуске Colab откладывает на оценку последние 5–8 эпизодов одного задания. Разложите эти сцены разнообразно перед записью. Проверьте в видео видимость пакетика, положение кружки, момент закрытия и открытия захвата и задержку между видами при заметном движении.

Без Leader можно использовать существующий ручной интерфейс команды, если он умеет записывать **действительно переданные** безопасному драйверу команды в позиции суставов, измеренные позиции и оба кадра на одном такте. Для записи непосредственно через `lerobot-record` альтернативный телеоператор или процессор должен выдавать шесть целей `*.pos` в тех же единицах. Выход клавиатурного управления в координатах захвата требует преобразования через IK. Обычная запись только измеренных поз или только видео не даёт корректную колонку `action`.

Источники: [SO-101](https://huggingface.co/docs/lerobot/so101), [запись и телеуправление](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/il_robots.mdx), [реализация записи](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/scripts/lerobot_record.py).

## 2. Формат, проверка и перенос данных

Сохраните всю папку **LeRobotDataset v3.0**. В `meta/` находятся информация о признаках и FPS, статистика, список задач и индексы эпизодов. В `data/` находятся Parquet с временными метками, позициями и действиями. В `videos/` находятся MP4 для обоих видов, а метаданные задают границы эпизодов внутри файлов.

| Поле | Значение |
| --- | --- |
| `observation.state` | Шесть измеренных позиций на текущем кадре |
| `action` | Шесть абсолютных команд позиции, переданных follower для этого такта |
| Порядок обеих колонок | `shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos`, `gripper.pos` |
| Единицы | Суставы руки в градусах при `use_degrees=true`, захват в шкале LeRobot `[0, 100]` |
| Камеры | `observation.images.top` → `camera1`, `observation.images.wrist` → `camera2` в препроцессоре SmolVLA |
| Задача | Одинаковый текст в записи, обучении и проверке. LeRobot восстанавливает его по `task_index` |

Проверка читает числовые строки целиком и декодирует кадры обоих потоков по выборке. `--video-stride 1` проверяет каждый кадр. Отчёт отмечает неподвижный захват и видеопотоки, похожие на замершие. Синхронность физических камер, правильность единиц и успешность эпизодов проверяются просмотром записи и по конфигурации, под которой она сделана.

```bash
python vla/check_dataset.py --repo-id "$DATASET_ID" --root "$DATA_ROOT" \
  --video-stride 1 --report dataset-report.json
```

После проверки скопируйте весь датасет в Drive или загрузите его в приватный репозиторий Hugging Face Hub с командного аккаунта:

```bash
hf auth login
hf upload "$DATASET_ID" "$DATA_ROOT" . --repo-type dataset --private
```

Источники: [LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), [единицы и порядок осей SO-101](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/robots/so_follower/so_follower.py).

## 3. Обучение в Colab

Откройте [train_smolvla_colab.ipynb](train_smolvla_colab.ipynb), подключите GPU, укажите путь к папке `vla/` и источник датасета. Для закрытого Hub добавьте секрет `HF_TOKEN` с правом чтения. Параметр `DATASET_REVISION` можно закрепить на хеше версии датасета. Видео декодируются через PyAV. Если GPU не работает с заданной сборкой PyTorch, сначала сверяйте драйвер и выбранную CUDA с инструкцией установки LeRobot.

- `smoke` — 5 эпизодов, 25 шагов и контрольный чекпоинт. Проверяет загрузку видео, веса, проход обучения и сохранение.
- `full` — 40–60 эпизодов, из них последние 12% отложены для оценки. Стартовый бюджет — 5000 шагов, сохранение и расчёт `eval_loss` каждые 1000 шагов. При нехватке памяти уменьшите `batch_size`. По логу выберите несколько чекпоинтов и сравните их на отложенных эпизодах.

Завершённые чекпоинты, лог и отчёт проверки копируются в указанную папку Drive. Параметры и статистика нормализации сохранены вместе с моделью. Скачайте **весь** каталог `pretrained_model/` выбранного шага, включая файлы процессоров. Для возобновления обучения сохраните весь каталог шага, включая состояние тренировки.

## 4. Офлайн-проверка на MacBook

```bash
python3.12 -m venv "$HOME/.venvs/hardaton-vla"
source "$HOME/.venvs/hardaton-vla/bin/activate"
python -m pip install 'lerobot[dataset,smolvla]==0.7.0'

python vla/offline_inference.py \
  --checkpoint /path/to/pretrained_model \
  --repo-id "$DATASET_ID" --root "$DATA_ROOT" \
  --episode 42 --frames 10 --device cpu --limits /path/to/limits.json
```

Подставьте идентификатор отложенного эпизода из отчёта. Для Hub вместо `--root` можно передать `--revision`. При первом запуске LeRobot может скачать токенизатор и файлы базового VLM. Скрипт читает записанные RGB-кадры и позиции, восстанавливает препроцессор и постпроцессор из чекпоинта и запрашивает один абсолютный целевой вектор на кадр. Проверяет форму `(1, 6)`, конечность чисел, диапазоны и соответствие контракту осей и камер из `vla-contract.json`. Выводит среднюю абсолютную ошибку отдельно для каждой оси, включая захват, и время инференса. Ошибка по захвату выражается в пунктах шкалы, по остальным осям — в градусах. Эти метрики сравнивают модель с демонстрацией. Для оценки успешности захвата нужен отдельный физический прогон.

`limits.json` — словарь, где у каждой из шести осей есть `min` и `max`. Для первой офлайн-проверки можно вынести в этот файл `observed_bounds` из `dataset-report.json`. Это диапазон записанных данных. Для интеграции используйте разрешённые границы и `max_step` из настроек калиброванного стенда.

## 5. Стыковка с драйвером

В существующем контуре драйвер должен получать именованные **кандидаты** на управление. Для каждого нового синхронизированного наблюдения вызывайте `checked_target(values, limits, current=measured_positions)` из `contract.py` до передачи кандидата драйверу. Сохраняйте его штатные проверки свежести кадра и телеметрии, ограничения скорости и траектории, готовность удержания и аварийную остановку. Для несовместимых единиц или порядка осей предусмотрите явное преобразование в адаптере драйвера. Любой отказ проверки требует штатной остановки контура. Интерфейс действующего драйвера нужно сверить с командой стенда перед подключением кандидатов.
