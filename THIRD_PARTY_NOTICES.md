# Third-party notices

## I-BFM code and pretrained model

- Source: https://github.com/Roboparty/I-BFM-Code
- Pinned commit: `61992a090f9f5425424d11d9cb562a04b7bbd054`.
- The upstream repository and existing project LICENSE use Creative Commons Attribution-NonCommercial 4.0 International. Preserve their license and attribution; this release does not grant additional commercial rights.
- The two `model.safetensors.part-*` Release assets are byte-identical to the upstream pretrained checkpoint parts. They are assembled by the downloader without changing the weights. Runtime banks and placement references are derivatives used by the v26 inference controller; they are not the original training dataset.

## Robot geometry

The runtime XML describes Unitree G1 with Revo2 hands. Meshes were supplied with the project simulation asset bundle and are included here in the exact form needed by the archived v26 model. The retained source bundle did not include a separate standalone mesh license. Third-party robot designs, marks and assets remain subject to their owners' rights; the project code license should not be interpreted as granting broader rights to these assets. Contact the relevant rights holders for uses beyond this research reproduction.

## Dependencies

MuJoCo, PyTorch and the packages listed in `requirements-runtime.txt` are installed separately. Their respective licenses apply. This repository does not redistribute an installed Python environment.
