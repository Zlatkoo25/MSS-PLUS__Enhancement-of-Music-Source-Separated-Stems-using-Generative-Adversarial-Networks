# Checkpoints

Weights are not stored in git. Download the released generator with

```bash
mssplus-checkpoint download mssplus-thesis --out checkpoints
```

## Releasing a checkpoint (maintainers)

```bash
mssplus-checkpoint info   stage2_epoch_30.pth                    # check epoch / format
mssplus-checkpoint export stage2_epoch_30.pth mssplus_thesis_generator.pth   # generator only, ~49 MB
mssplus-checkpoint hash   mssplus_thesis_generator.pth
```

Upload `mssplus_thesis_generator.pth` (GitHub Release asset, Hugging Face Hub or Zenodo
for a DOI), then set `url` and `sha256` for `mssplus-thesis` in
`mssplus/tools/checkpoint_cli.py`. Record which stage-2 epoch it is.
