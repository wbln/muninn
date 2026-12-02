# gigaam-stt — OpenAI-совместимый STT-сервис на GigaAM v4

Пакетный «файл → текст» поверх [GigaAM v4](https://github.com/salute-developers/GigaAM)
(Сбер, MIT, 238M, RNN-T, ru-en). Только CPU, без GPU. Контракт — OpenAI
`POST /v1/audio/transcriptions`, поэтому в LiteLLM сервис подключается как
обычный провайдер `openai` и используется тем же алиасом `STT`, что и раньше.

Живёт в `stt/`, собирается отдельным образом, к основному приложению muninn не
относится.

## Что внутри

| | |
|---|---|
| Модель | `v4_rnnt` (двухголовая), берётся голова **`e2e`** — текст с пунктуацией и заглавными |
| Python | 3.11-slim (trixie), torch/torchaudio **2.9.1** с CPU-only индекса |
| GigaAM | с GitHub `salute-developers/GigaAM@main` (на PyPI v4 нет) |
| Веса | скачиваются на билде в образ: `v4_rnnt.ckpt` (464 MiB) + `vad.ckpt` (5.2 MiB) + два sentencepiece-токенайзера |
| Декодирование | `ffmpeg` внутри образа: любой вход → 16 kHz mono PCM16 wav |
| Длинное аудио | штатный `transcribe_longform` с встроенным GigaAM VAD (не режем руками по 30 с) |
| Память | `mem_limit: 4g` на контейнере |

Почему не PyPI: релиз `gigaam` с PyPI не знает про v4 и пинит `torchaudio<=2.5.1`,
который не ставится на свежие Python. В `main` зависимости другие
(`torch>=2.6`, `torchaudio>=2.6`), поэтому ставим с GitHub, а `torch`/`torchaudio`
берём из `https://download.pytorch.org/whl/cpu`, чтобы не тянуть CUDA (~3 GB).

## Сборка

```sh
cd stt
docker compose build            # или: docker build -t gigaam-stt:latest .
```

Первый билд качает ~500 MiB весов и ~250 MiB CPU-wheels. Повторный билд при
неизменённых аргументах ничего не качает: слои с torch и с весами кэшируются
docker'ом, а `COPY app/` стоит после них, поэтому правка кода пересобирается за
секунды.

Сбросить кэш весов (например, апстрим обновил чекпойнт под тем же именем):

```sh
docker compose build --build-arg GIGAAM_MODEL_VERSION="v4_rnnt+$(date +%s)"
# тег после + игнорируется при скачивании, он только ломает слой
```

Аргументы сборки: `TORCH_VERSION` (2.9.1), `GIGAAM_REF` (main),
`GIGAAM_MODEL_VERSION` (v4_rnnt).

## Запуск

```sh
cd stt
docker compose up -d
docker compose logs -f gigaam-stt     # ждём "model gigaam-v4 ready in N.NNs"
curl -s localhost:8080/health | python3 -m json.tool
```

Модель грузится при старте контейнера (несколько секунд на 4 vCPU) и держится в
памяти; `/health` до готовности отвечает 503, `start_period` healthcheck'а — 180 с.

## API

### `POST /v1/audio/transcriptions`

multipart: `file` (wav/mp3/m4a/ogg/opus/mp4 — всё, что понимает ffmpeg),
опционально `model` (значение игнорируется, сервис всегда честный `gigaam-v4`),
`language` (игнорируется: модель ru-en сама решает), `response_format`
(`json` по умолчанию, `text` — голый текст, `verbose_json` — текст плюс
сегменты с таймстампами VAD; именно `verbose_json` шлёт LiteLLM). Прочие поля OpenAI
(`prompt`, `temperature`, ...) принимаются и игнорируются.

```sh
curl -s -F "file=@sample.wav" -F "model=gigaam-v4" http://localhost:8080/v1/audio/transcriptions
# {"text":"Нормальная, знаешь, штука, что вот эти вот все..."}
```

С `response_format=verbose_json` (то, что шлёт LiteLLM) к тексту добавляются
сегменты — для длинных файлов это реальные границы VAD:

```json
{"task":"transcribe","duration":71.25,"text":"Вечерня отошла давно, ...",
 "segments":[{"id":0,"start":0.32,"end":12.48,"text":"Вечерня отошла давно, ..."}]}
```

Ошибки — в формате OpenAI: `{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}`

| Код | Когда |
|---|---|
| 400 | нет файла, пустой файл, ffmpeg не смог декодировать, неподдерживаемый `response_format` |
| 413 | upload больше `GIGAAM_MAX_UPLOAD_MB` или аудио длиннее `GIGAAM_MAX_AUDIO_SECONDS` |
| 500 | сбой инференса |
| 503 | модель ещё не загрузилась |

### `GET /v1/models`

```json
{"object":"list","data":[{"id":"gigaam-v4","object":"model","created":1764576000,"owned_by":"salute-developers","root":"gigaam-v4","parent":null}]}
```

### `GET /health`

```json
{"status":"ok","model":"gigaam-v4","model_revision":"v4_rnnt","head":"e2e","device":"cpu",
 "threads":4,"loaded":true,"loaded_at":"2026-12-01T08:41:12+00:00","load_seconds":9.31,
 "uptime_s":120.4,"inflight":0,"last_error":null}
```

## Настройки (env)

| Переменная | По умолчанию | Зачем |
|---|---|---|
| `GIGAAM_MODEL_DIR` | `/models/gigaam` | где лежат веса (в образе) |
| `GIGAAM_MODEL_NAME` | `v4_rnnt` | ревизия модели |
| `GIGAAM_HEAD` | `e2e` | `e2e` — с пунктуацией, `raw` — без |
| `GIGAAM_THREADS` | авто (лимит cgroup → аффинность) | intra-op потоков torch |
| `GIGAAM_MAX_CONCURRENCY` | `1` | сколько запросов крутится одновременно (1 = очередь; бережёт RAM) |
| `GIGAAM_FR_BATCH_SIZE` | `4` | батч сегментов в длинноформатном проходе |
| `GIGAAM_VAD_BATCH_SIZE` | `32` | батч VAD |
| `GIGAAM_SHORT_LIMIT` | `29.5` | файлы короче (сек) идут без VAD-прохода |
| `GIGAAM_MAX_UPLOAD_MB` | `512` | лимит upload |
| `GIGAAM_MAX_AUDIO_SECONDS` | `14400` | лимит длительности |
| `GIGAAM_WARMUP` | `1` | прогнать оба пути на тишине при старте |
| `GIGAAM_LOG_LEVEL` | `INFO` | |
| `GIGAAM_PORT` | `8080` | порт в compose |
| `GIGAAM_MEM_LIMIT` / `GIGAAM_CPUS` | `4g` / `4` | лимиты контейнера в compose |

## Ресурсы и RTF

Замерено реально на боевом хосте сервиса: Debian 13 в контейнерной виртуализации,
**4 vCPU**, 8 GB RAM, docker 29.10.1 / compose v5.8.1. Контейнер с `cpus: 4`,
`mem_limit: 4g`, `GIGAAM_THREADS=4`, голова `e2e`, машина в момент замера
простаивала (load < 2). RTF = секунд обработки на секунду аудио, считается по
`curl` (включая upload, ffmpeg-декодирование и инференс).

| Фрагмент | Аудио | Стена | RTF |
|---|---|---|---|
| `example.wav` — GigaAM, читает Пушкина (короткий путь, без VAD) | 11.3 с | 4.24 с | **0.376** |
| `long_example.wav` — GigaAM, 71 с (длинноформатный путь через VAD) | 71.2 с | 42.20 с | **0.592** |
| DevZen 561, кусок 190 с — живая IT-речь | 190.0 с | 110.78 с | **0.583** |
| **Итого** | **272.5 с** | **157.2 с** | **0.577** |

То есть ~0.58 с процессорного времени на секунду аудио, ≈1.7× реального времени
на четырёх ядрах. Короткие файлы быстрее (0.38) — на них нет VAD-прохода.
Замер сделан на свободной машине. Если рядом крутится что-то тяжёлое (в тот же
день на хосте жил muninn-стек), RTF деградирует вместе с доступными ядрами:
тот же набор файлов на фоне рабочего muninn дал 0.84 вместо 0.58. Это про
конкуренцию за 4 vCPU, а не про регрессию сервиса.

Память: RSS контейнера 1.41 GiB (пик 1444 MiB при `fr_batch_size=4` на 190-секундном
файле), лимит 4 GiB — с двукратным запасом. Старт: загрузка модели + VAD + warmup
— 12.27 с. Образ: 3.33 GB на диске (998 MB сжатого контента), из них 469 MiB — веса.

## Где живёт

Собирается из `stt/` этого репозитория (`compose.yaml`), образ `gigaam-stt:latest`,
контейнер `gigaam-stt` (`0.0.0.0:8080->8080`, `restart: unless-stopped`).
На боевом размещении — отдельная машина на Apple Silicon (образ arm64,
`GIGAAM_THREADS=8`), алиас `STT` в гейтвее указывает на её `:8080/v1`.
Логи: `docker compose logs -f gigaam-stt` (json-file, 3×10 MB).


## Проверка

```sh
cd stt
./smoke.sh                       # против http://127.0.0.1:8080
BASE_URL=http://<host>:8080 ./smoke.sh
```

`smoke.sh` сам скачивает тестовые аудио (два официальных примера GigaAM и
кусок эпизода DevZen как «живая» речь с IT-терминами), прогоняет их реальным
`curl`, печатает текст, длительность, wall-time и RTF по каждому файлу и
сводный RTF, проверяет `/health`, `/v1/models`, `response_format=text`,
наличие латинских IT-слов в транскрипции и обработку ошибок (мусор вместо
аудио, отсутствие файла). В конце `RESULT: OK` или `RESULT: FAIL` с кодом
возврата.

## Подключение к LiteLLM

```yaml
- model_name: STT
  litellm_params:
    model: openai/gigaam-v4
    api_base: http://<host>:8080/v1
    api_key: not-needed
```

## Ограничения

- Только CPU. Один запрос в работу по умолчанию (`GIGAAM_MAX_CONCURRENCY=1`) —
  остальные ждут в очереди; это осознанно, чтобы не раздуть RAM.
- `response_format` поддерживается `json`, `text` и `verbose_json` (сегменты —
  реальные границы VAD для длинных файлов, один сегмент на весь файл для
  коротких). `srt`/`vtt` не делаем: 400 с внятным сообщением.
- Word-level timestamps не включены (есть в модели, но контракту не нужны).
- Русифицированные английские слова голова `e2e` часто пишет кириллицей
  (на живом подкасте «с Java-ми» превратилось в «сжавами»), а произнесённые
  отчётливо остаются латиницей — «DNS-серверов», «Go-программ». Это свойство
  модели, не обёртки; проверено на реальном аудио, не на синтезе.
- Никаких записей наружу: временные файлы живут в `/tmp` контейнера и удаляются
  в `finally`; единственная запись вовне — логи контейнера.
