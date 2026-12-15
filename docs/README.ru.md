# Zyapa ASR — руководство

Библиотека `@zil-digital/zyapa-asr` содержит вычислительное ядро Zyapa ASR: распознавание Whisper, диаризацию pyannote → NeMo TitaNet → k-means и объединение результатов. Готового интерфейса, живого режима, записи микрофона и экспорта файлов здесь нет — они остаются в основном приложении.

Основная документация и справочник API: [README.md](../README.md), [docs/api.md](api.md).

## Установка

До публикации в npm используется тег GitHub:

```bash
npm install github:rovn-m/zyapa-asr-lib#v0.1.0 onnxruntime-web  # браузер
npm install github:rovn-m/zyapa-asr-lib#v0.1.0 onnxruntime-node@1.30.0 # Node.js
```

## Браузер

```ts
import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";

const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
});

try {
  const result = await pipeline.process(file, {
    language: "ru",
    numSpeakers: null,
    seed: 42,
    onProgress: console.log,
  });
  console.log(result.utterances);
} finally {
  await pipeline.dispose();
}
```

`file` может быть `File`, `Blob`, `ArrayBuffer` или объектом `{ samples: Float32Array, sampleRate }`. Для тяжёлых вычислений используйте Web Worker приложения; готовый шаблон — [examples/browser-worker.ts](../examples/browser-worker.ts).

## Node.js

```ts
import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createNodePipeline, readWavFile } from "@zil-digital/zyapa-asr/node";

const pipeline = createNodePipeline({
  nemoModelPath: "/absolute/path/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
});

try {
  const audio = await readWavFile("meeting.wav");
  const result = await pipeline.process(audio, {
    language: "ru",
    seed: 42,
  });
  console.log(result.utterances);
} finally {
  await pipeline.dispose();
}
```

Node-путь принимает PCM. Встроенный reader поддерживает только несжатый PCM16 WAV; MP3 нужно предварительно декодировать внешним инструментом.

## Что важно при использовании

- Внутри конвейера всегда mono PCM 16 кГц; другая частота ресемплируется.
- `numSpeakers: null` включает автооценку, максимум 8 спикеров. Если число известно, задайте его явно.
- `seed` делает кластеризацию воспроизводимой. По умолчанию используется `Math.random`.
- Один экземпляр pipeline выполняет одну операцию. Для параллельных записей создавайте отдельные экземпляры.
- `AbortSignal` отменяет работу между вызовами инференса; уже запущенный нативный вызов может завершиться.
- Всегда вызывайте `dispose()` в `finally`.
- `utterances[].words` исторически содержит ASR-чанки, а не настоящие пословные таймкоды.
- Перекрытие речи доступно в `result.diarization`, но одна ASR-реплика получает одного спикера.
- Первый запуск может скачивать модели. Аудио и текст библиотека наружу не отправляет.

## Модели

Веса не входят в репозиторий и tarball. Источник проверенного NeMo ONNX, размер, SHA-256, лицензии Whisper/pyannote/NVIDIA и настройки offline/self-hosting описаны в [docs/models.md](models.md).

## Перенос основного приложения

Соответствие старых импортов новым, сохранение live-режима, перенос worker-обёрток и порядок миграции описаны в [docs/migration.md](migration.md). Реальные аудиофикстуры и расшифровки не публикуются; локальный DER/WER runner описан в [docs/quality.md](quality.md).

Код библиотеки распространяется под MIT, © 2024–2026 ZIL DIGITAL LLC. Модели имеют собственные лицензии.
