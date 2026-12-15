# Synthetic test fixtures

`mel-golden.json` contains 80 × 11 normalized log-mel values generated from the original Zyapa ASR product's `melFeatures` on the synthetic PCM sequence below. It contains no recording, voice data, transcript, or personal data.

```ts
const samples = new Float32Array(1600);
for (let index = 0; index < samples.length; index++) {
  samples[index] = ((index % 17) - 8) / 100 + Math.sin(index * 0.3) * 0.02;
}
```

The library's fixed STFT/Slaney-mel frontend is compared against all 880 values with maximum absolute tolerance `0.00002` to allow for independent FFT floating-point differences.
