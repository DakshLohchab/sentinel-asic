# Source recordings

The runner downloads [Speech Commands v0.02](https://www.tensorflow.org/datasets/catalog/speech_commands) by Pete Warden, Google, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the paper](https://arxiv.org/abs/1804.03209). Source audio is excluded from Git. Waveform figures and their numerical samples are excerpts with fixed PCM scaling, padding and annotated noise mixtures, under the same attribution. See the generated example metadata for filenames.

The archive is verified against the [TensorFlow Datasets SHA-256](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/speech_commands/checksums.tsv). Extraction permits regular WAV files and dataset documents. Complete files and resumable byte ranges stay under downloads. A successful extraction writes a marker under v2. To repair a damaged extraction, move v2 aside and rerun. The runner rebuilds manifests/speech.csv from the original lists, checks all recording and speaker partitions and saves aggregate statistics in manifests/splits.json.

Optional external noise can be added under external in config.yaml. Use only material with suitable permissions, retain the attribution and assign each original source to one split. For example, replace the placeholders in this YAML before running.

```yaml
external:
  - path: data/local/ambience.wav
    split: test
    attribution: "Creator, title, license, source URL"
```

Use mono 16-bit PCM at 16 kHz, at least 2.048 seconds long. Exact duplicate file digests are rejected. Check for shared origins or edits manually. External files are excluded from Git.
