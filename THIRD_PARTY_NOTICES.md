# Third-party code and data

## Code adapted in this repository

| Component | Source | Licence |
|---|---|---|
| Generator (`mssplus/models/generator.py`): dense-block U-Net (`DenseBlock`, `I_Block`, `E_Block`, `D_Block`, `AddFreqEncoding`, crop blocks), ported from TensorFlow to PyTorch | E. Moliner, V. Välimäki, *A Two-Stage U-Net for High-Fidelity Denoising of Historical Recordings*, ICASSP 2022. <https://github.com/eloimoliner/denoising-historical-recordings> | MIT, © 2021 Eloi Moliner Juanpere |
| Multi-resolution STFT loss (`mssplus/losses.py`: `STFTLoss`, `MultiResolutionSTFTLoss`, spectral convergence, log-magnitude loss) | R. Yamamoto, E. Song, J.-M. Kim, *Parallel WaveGAN*, ICASSP 2020. <https://github.com/kan-bayashi/ParallelWaveGAN> | MIT, © 2020 Tomoki Hayashi |
| Multi-scale discriminator design, LSGAN and feature-matching losses | K. Kumar et al., *MelGAN*, NeurIPS 2019; J. Kong et al., *HiFi-GAN*, NeurIPS 2020 | re-implemented |
| Fréchet Audio Distance | K. Kilgour et al., *Fréchet Audio Distance*, Interspeech 2019; VGGish via `torchvggish` | metric definition |

Both MIT licences require their copyright and permission notices to be kept with
substantial portions of the code. They are reproduced below.

### denoising-historical-recordings

```
MIT License

Copyright (c) 2021 Eloi Moliner Juanpere

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### ParallelWaveGAN

```
The MIT License (MIT)

Copyright (c) 2020 Tomoki Hayashi <hayashi.tomoki@g.sp.m.is.nagoya-u.ac.jp>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Tools used to create inputs and baselines (not redistributed)

* Spleeter (Deezer Research), `spleeter:2stems`: MIT.
* Demucs v4 / HTDemucs (Meta AI): MIT.

## Data

MUSDB18-HQ (Rafii et al., 2019) is not redistributed. `samples/` contains one
MSS+ output derived from a MUSDB18-HQ track, included for demonstration under
the dataset's research-use terms.
