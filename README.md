# Проверка моделей FINN и HG-PIPE

Комплект содержит исходные графы и веса, фактические входы инструментов, контрольные векторы, отчёты Vivado и три трассированных контрольных точки для Alveo U250. Большие файлы хранятся через Git LFS. Для переноса без сервера скопируйте папку целиком, включая скрытую папку `.git` и её хранилище `.git/lfs`.

## Получение комплекта

Установите Git LFS, войдите в GitHub с аккаунтом, у которого есть доступ к репозиторию, и выполните:

```bash
git lfs install
git clone https://github.com/ErinyerLaw/fpga-model-test-kit.git
cd fpga-model-test-kit
git lfs pull
sha256sum -c SHA256SUMS
```

[Короткая инструкция для тестов](TESTS.txt)

## Что проверено

| Модель | Что поступило в синтез | Проверка и стадия |
| --- | --- | --- |
| [CNV 2W2A](models/cnv/README.md) | Исходная квантованная CNV. В экспорт добавлена декларация opset `onnx.brevitas`. FINN перенёс масштабы и настроил параллелизм | На трёх синтетических изображениях различие логитов ≤ 1,2 × 10⁻⁷. Трассировка U250 завершена. После неё на одном входе совпали все 10 значений |
| [ResNet-18 CIFAR-10](models/resnet18/README.md) | Исходный файл ONNX побайтно совпал с входом компилятора. FINN перевёл вычисления в фиксированную точку с входом INT16 и 12 дробными битами, преобразовал масштабирование и сохранил остаточные ветви | На трёх синтетических изображениях top-1 совпал, максимум разницы логитов 1,008. Трассировка U250 завершена. После трассировки симулятор остановился при нехватке памяти. 10/10 на контрольном векторе подтверждены программно |
| [DeiT-Tiny HG-PIPE](models/deit-tiny/README.md) | Квантованная реализация авторов. Все 1 009 файлов весов и эталонных данных в сборке совпали с авторскими побайтно. Для PATCH_EMBED изменены параллелизм каналов до 32 и хранение весов в URAM с загрузкой при запуске | Трассировка U250 завершена. В RTL до трассировки 10 000/10 000 выходных значений совпали на десяти повторах одного входа. Прямое сравнение с FP32 DeiT и точность на ImageNet пока отсутствуют |
| [YOLOv8n](models/yolov8n/README.md) | Исходный FP32 ONNX, экспорт Brevitas с квантованием, аппаратные преобразования FINN, переработка DFL и полиномиальная аппроксимация sigmoid | У адаптированного графа на одном входе полином изменил координаты до 26,334 пикселя и оценки класса до 0,006379 относительно точной sigmoid в том же графе. Для VU9P упаковка 48 FIFO сохранила все 705 600 выходных значений на том же входе. Сборка VU9P дошла до экспорта HLS-блоков, готовый DCP отсутствует |

Этот тест на контрольном входе проверяет перенос вычислений. Точность по датасетам и скорость на физической плате пока не измерены. [Проверка скрипта](reports/package-verification.md).

- `models/` — ONNX, код HG-PIPE и контрольные векторы. `original.onnx` — исходный снимок, `software-before-hardware.onnx` и `folded-software.onnx` — модели для CPU-сравнения, `stitched-graph.onnx` — снимок графа после сборки. `trial-packed-vu9p.onnx` — кандидат YOLO для VU9P.
- `artifacts/` — трассированные `routed.dcp` для CNV, ResNet-18 и DeiT-Tiny на Alveo U250.
- `reports/` — [FINN](reports/finn/README.md), [HG-PIPE](reports/hg-pipe/README.md), программные проверки `audit-*.json` и [проверка FIFO VU9P](reports/yolov8n-virtex/fifo_check.json).
- `tools/finn-synthesis/` — скрипты синтеза, подготовки FIFO и проверок из среды WSL. Эти скрипты используют установленную рабочую среду и локальные пути, выводимые в журнале. Переносимый запуск оценки описан ниже.
- `SHA256SUMS` — контрольные суммы моделей, входных векторов и DCP. В Linux из корня выполните `sha256sum -c SHA256SUMS`.

## Проверка на другом ПК

Для оценок на CPU достаточно Python 3.10, Git LFS для распаковки файлов и места для датасетов. Установка в чистой среде в Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
```

Первичная проверка на сохранённых входах:

```bash
python verify_reference.py --model cnv
python verify_reference.py --model resnet18
python verify_reference.py --model yolov8n
```

| Модель | Стандартная выборка | Как задать | Метрика |
| --- | --- | --- | --- |
| CNV, ResNet-18 | CIFAR-10 test, 10 000 изображений | `--dataset /data/cifar-10-batches-bin/test_batch.bin` | top-1, top-5 |
| YOLOv8n | COCO val2017, 5 000 изображений | `--dataset /data/coco/val2017 --annotations /data/coco/annotations/instances_val2017.json` | mAP@0.50 и mAP@0.50:0.95 |
| [DeiT-Tiny HG-PIPE](models/deit-tiny/README.md) | ImageNet ILSVRC2012 validation, 50 000 изображений | `--dataset /data/imagenet/hg-inputs.jsonl --variant adapted --runner board_driver:infer` | top-1, top-5 |

[Скачать CIFAR-10 Binary](https://cave.cs.toronto.edu/kriz/cifar.html) · [Скачать COCO](https://cocodataset.org/#download) · [Доступ к ILSVRC2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

```bash
for model in cnv resnet18; do
  for variant in original adapted; do
    python evaluate.py --model "$model" --variant "$variant" \
      --dataset /data/cifar-10-batches-bin/test_batch.bin \
      --output "results/$model-$variant.json"
  done
done
for variant in original adapted; do
  python evaluate.py --model yolov8n --variant "$variant" \
    --dataset /data/coco/val2017 --annotations /data/coco/annotations/instances_val2017.json \
    --output "results/yolov8n-$variant.json"
done
```

Для первого запуска добавьте `--limit 10`. JSON фиксирует объём выборки и режим прогона. Для CIFAR CNV получает RGB, делённое на 255, ResNet-18 получает RGB с нормализацией, адаптированная версия ResNet-18 — соответствующий целочисленный Q12. Для COCO скрипт использует RGB с вписыванием в квадрат 640 × 640, padding 114 и одинаковую постобработку для обоих вариантов. Результат полного прогона следует сравнивать между вариантами с теми же настройками ввода, порогов и NMS.

### ImageNet для HG-PIPE

В `hg-inputs.jsonl` каждая строка задаёт имя исходного изображения, индекс класса в порядке выходов головы HG-PIPE и путь к заранее подготовленному входу относительно файла списка.

```json
{"image":"ILSVRC2012_val_00000001.JPEG","label":65,"input":"inputs/ILSVRC2012_val_00000001.npy"}
```

Число 65 иллюстрирует формат. Используйте фактическое соответствие меток и классов весов HG-PIPE. Вход — массив `[196,768]` со знаковыми 8-битными значениями в порядке PATCH_EMBED. Поддерживаются NumPy `.npy` и данные в формате авторского `.bin` с little-endian int64. Для полного прогона нужны подтверждённое преобразование ImageNet в этот формат и адаптер для HG-PIPE. В материалах авторов, использованных при сборке, сохранён контрольный вход. Преобразование всех исходных JPEG и рабочий адаптер для другой платы пока отсутствуют. [Исходники HG-PIPE](https://github.com/hguq/HG-PIPE)

### Физическая плата и результат Vivado

- На **Alveo U250** для тестирования CNV, ResNet-18 или DeiT-Tiny нужны Linux, подходящая платформе версия XRT, рабочий драйвер и сборка ядра в образ `.xclbin` для установленной оболочки платы. В комплекте сохранены трассированные DCP ядер. Перед запуском их нужно интегрировать с интерфейсом платы, собрать образ и добавить вызов из хост-программы. [Документация AMD для Alveo](https://docs.amd.com/r/2022.2-English/ug1393-vitis-application-acceleration/Using-Alveo-Accelerator-Cards?contentId=FnrbGhVDg0J_c~pSQAl5fQ)
- Для **Virtex UltraScale+** нужен точный part и плата с известным интерфейсом обмена. Для прогона выбран `xcvu9p-flga2104-2-i`. Физический запуск потребует подходящий битстрим или `.xclbin` и хост-адаптер для этой платы. Сборка VU9P от 05.12.2026 дошла до экспорта HLS-блоков. Готовый DCP отсутствует.
- Для проверки DCP в Vivado требуется версия 2026.1 с действующей лицензией. Для повторной симуляции ResNet-18 предпочтительна машина с 64 ГБ ОЗУ. Предыдущий `xelab` был завершён при нехватке памяти даже при использовании swap.

Хост-адаптер задаётся как импортируемая функция `--runner board_driver:infer`. Сначала прогоните `python verify_reference.py --model <модель> --runner board_driver:infer`. Затем добавьте тот же `--runner` к `evaluate.py` и выберите `--variant adapted`. Функция должна синхронно принять один NumPy-тензор и вернуть один выход в формате таблицы. Для измерения FPS с учётом передачи данных функция должна дождаться чтения результата с платы.

| Модель | Вход хост-адаптера | Выход хост-адаптера |
| --- | --- | --- |
| CNV | float32 RGB `[1,3,32,32]` | 10 логитов, `[1,10]` |
| ResNet-18 | INT16 Q12 `[1,3,32,32]` | 10 логитов в исходном масштабе, `[1,10]` |
| YOLOv8n | float32 RGB `[1,3,640,640]` | `[1,84,8400]` с декодированными XYWH и оценками классов |
| DeiT-Tiny | INT8 `[1,196,768]` | 1 000 логитов, `[1,1000]` |

Для хост-адаптера FINN преобразование в формат шины, укладку каналов и восстановление масштаба выхода задавайте по артефактам конкретной модели. Поле `runner_fps` в JSON измеряется на том вычислителе, который выбрали при запуске. Для CPU или симуляции это их скорость.
