# Urban environmental perception gaps and mental health

## Current analysis: eight environmental dimensions and MM-GTGNNWR

The current analysis code is in [`src/mm_gtgnnwr`](src/mm_gtgnnwr) and [`workflow_workspace`](workflow_workspace). The latter preserves the study's source-specific processing stages and analysis scripts, with a provenance manifest linking public files to the executed source hashes. It covers text/ABSA and large-model checks, image/video extraction, fitting-side O/S/D measurement, geographic training and scoring, integrated gradients, local sensitivities, graph-message perturbations, community contrasts, seven planning targets at three intensities, residual diagnostics and statistical figures.

Start with [CURRENT_WORKFLOW.md](docs/CURRENT_WORKFLOW.md). The standalone operators retain the executed MM architecture and training loop, and existing checkpoint-parity checks are in [video8_RELEASE_VERIFICATION.json](data_manifest/video8_RELEASE_VERIFICATION.json). `workflow_workspace` is a research source tree, not an automatic downloader or a single-command empirical rerun. External source tables, model assets and provider permissions are required. No experiment is launched by installation.

The older V211 files below are retained as historical material; they are not the current eight-domain measurement or checkpoint version. Current results remain proxy analyses (`formal=false`). Numerical metrics retain all registered comparisons and extreme predictions. No claim that MM wins every comparison is imposed on the data.

```bash
pip install -e ".[figures,test]"
pytest -q
python scripts/plot_source_tables.py --help
```

Deep-learning training additionally requires a compatible CUDA PyTorch installation; CPU fallback is not used. Provider media, private feature arrays, held targets, checkpoints, credentials, proprietary Helvetica files, Word builders and manuscript automation are not included. External comparator implementations retain their own licences and acquisition requirements.

## Historical release documentation

# Urban environmental subjective–objective divergence and mental health

This repository accompanies our study of how measured urban conditions and
place-linked expressions of those conditions relate to neighbourhood mental
health. We aligned ten objective environmental dimensions with ten dimensions
derived from place-linked text and imagery across 8,440 tract–years in 885
Chicago census tracts (2014–2023). Their signed subjective–objective contrast
was examined alongside the original measurements in a multimodal geographical–
temporal graph neural network weighted regression (MM-GTGNNWR).

The analysis addresses three questions: how to measure the contrast on a common
tract–year scale; how its association with area-level frequent mental distress
varies across space and time; and how socioeconomic context and modelled
environmental changes shape the distribution of predicted burden. In 32
outcome-blind spatial holdouts, adding the explicit signed contrast did not
improve pooled prediction. Local coefficients, graph-relation diagnostics and
scenario responses provide complementary descriptions of the fitted model.

## Code for the study

| Research component | Where to start |
| --- | --- |
| MM-GTGNNWR architecture and transparent local-coefficient head | [`src/mm_gtgnnwr/model_contract.py`](src/mm_gtgnnwr/model_contract.py) |
| Quantitative visualizations, including spatial predictions, signed coefficients, relation diagnostics and socioeconomic analyses | [`figure_snapshot/figures/`](figure_snapshot/figures/) |
| Earlier registered quantitative-figure suite | [`figures/`](figures/) and [`reproducibility/`](reproducibility/) |
| Figure-source provenance and external-data registry | [`data_manifest/`](data_manifest/) |
| Released numerical source data and study tables | [`source_data/`](source_data/) |

The quantitative figure code includes the multiyear coefficient maps and
signed-sensitivity panels used in the current analysis. Figure scripts and their
source-data requirements are described in the [reproducibility guide](REPRODUCIBILITY.md).

## Getting started

The package requires Python 3.11 or newer. Install the public code and run its
tests with:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The optional PyTorch model check requires `.[model,test]`. Figure dependencies
and platform-specific locked environments are listed in the
[reproducibility guide](REPRODUCIBILITY.md). The tests check the released code;
they do not rerun the study's spatial folds.

## Data and reproducibility

The repository includes selected derived [figure and table source data](source_data/README.md),
their SHA-256 manifest, and code that rebuilds Table 1, Supplementary Tables
S1–S13 and the separate synthetic Fig. 6 from released inputs. The remaining
figure renderers still require additional geometry or upstream results; the
complete training runner and restricted platform inputs are not distributed. See the
[Data Availability](docs/DATA_AVAILABILITY.md) and
[Code Availability](docs/CODE_AVAILABILITY.md) statements for the release scope
and access information. Place-linked text and imagery are analysed as
tract–year expressions; scenario outputs are model-projected mitigation
potential.

## Citation and licence

Please use [`CITATION.cff`](CITATION.cff) when citing the code. The original code
is released under the [MIT licence](LICENSE); bundled fonts retain their
[separate terms](THIRD_PARTY_NOTICES.md). The authors' original rights in the
released [source data](source_data/) are licensed separately under
[CC BY 4.0](source_data/LICENSE.md); third-party rights are excluded.
