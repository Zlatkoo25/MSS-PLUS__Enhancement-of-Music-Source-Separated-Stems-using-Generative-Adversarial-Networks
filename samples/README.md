# Audio samples

35.1 s excerpt (starting 16.71 s into the track) of *Tom McKenzie – Directions*, MUSDB18-HQ
test set. Mono, 44.1 kHz, 16-bit. This is the excerpt used for the spectrogram-difference
figure in the paper (Fig. 9).

| file | content |
|---|---|
| `tom_mckenzie_directions_spleeter.wav` | Spleeter 2stems vocal estimate: the MSS+ input (channel average of the stereo stem) |
| `tom_mckenzie_directions_mssplus.wav` | The same excerpt after MSS+ (thesis checkpoint and inference pipeline) |

The two files are sample-aligned. The input has essentially no energy above ~11 kHz,
the bandwidth limit of the Spleeter 2stems model. The MSS+ output does.

Reproduce the output (once the checkpoint is released):

```bash
mssplus-enhance --checkpoint checkpoints/mssplus_thesis_generator.pth \
    --input samples/tom_mckenzie_directions_spleeter.wav --output enhanced.wav
```

MUSDB18-HQ audio is distributed for research purposes only; these excerpts are included
for demonstration under those terms.
