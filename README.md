## MSS+: Enhancement of Music Source Separated Stems using Generative Adversarial Networks

This project focuses on enhancing degraded vocal stems produced by legacy music source separation (MSS) systems (ie. Spleeter, OpenUnmix) using a U-Net style GAN as a post-processing add-on. 

While legacy MSS models tend to have audible artifacts, stem cross-bleed, and poor reconstruction capacity of spectral information, the package tends to be magnitudes lighter and faster.
MSS+ bridges the quality gap between State-Of-The-Art and legacy models by fixing those issues that plague legacy MSS models, while still maintaining the magnitudes lighter computational requirements.
The result is an MSS model that is as good as State-Of-The-Art models while being as light and fast as a legacy MSS model, achieving the best of both worlds.

A Jupyter notebook is provided that contains the entire pipeline from initialization, dataset prep, to training and evaluation, with clear labelling. 
To set manual datapaths, check relevant variables with placeholder text in cells of the relevant section(s).
To run, first install dependencies from the "environment.yaml" file.
