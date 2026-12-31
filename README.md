<p float="left">
    <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/eo-tools.svg" width="300">
</p>

# **From complex SAR data to geospatial information**

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/eo-tools.svg)](https://anaconda.org/conda-forge/eo-tools) [![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/eo_tools.svg)](https://anaconda.org/conda-forge/eo_tools)

EO-Tools is an open-source Python toolbox designed to facilitate the exploitation of complex SAR data in geospatial applications, with a primary focus on Sentinel-1 TOPS SLC products.

It provides reusable processing components for extracting amplitude, interferometric phase, coherence and polarimetric information, as well as geocoding these quantities into a common geographic framework.

Its native Python implementation allows engineers and EO practitioners to integrate their own algorithms at different stages of the processing chain and develop custom processing pipelines within the scientific Python ecosystem.

The toolbox is designed with efficiency in mind. Its compact codebase facilitates understanding, maintenance and adaptation, while support for partial Sentinel-1 products enables processing to be restricted to areas of interest, reducing data transfer, storage and computational requirements.

Available through conda-forge, EO-Tools is easy to install and integrate into existing Python environments. Its lightweight architecture and independence from external SAR processing engines facilitate deployment across local workstations, servers and cloud platforms.

EO-Tools is fully open source under the MIT license, allowing unrestricted use in both research and commercial applications. It is designed to serve as a reusable foundation for custom SAR processing pipelines, without licensing fees or restrictions on deployment and integration.

Complementary support for DEMs and Sentinel-2 imagery facilitates the integration of SAR-derived information with other geospatial data.

## Examples

**New: Custom temporal visualization over Erta Ale.** This example uses
EO-Tools' core functions to build a custom Sentinel-1 burst-stack workflow.
The RGB composite shows which of five consecutive 12-day pairs had the
strongest decorrelation at each pixel. Follow the
[burst stack tutorial](https://github.com/odhondt/eo_tools/blob/main/notebooks/s1-stack-core-demo.ipynb) to reproduce the
workflow from partial-product download through geocoding.

[![Geocoded Erta Ale composite with colors showing the date pair of peak decorrelation.](https://raw.githubusercontent.com/odhondt/eo_tools/main/data/Erta-Ale-Temp-Decorr.png)](https://raw.githubusercontent.com/odhondt/eo_tools/main/data/Erta-Ale-Temp-Decorr.png)

Here are examples of EO-Tools outputs showing a Sentinel-1 dual-polarization amplitude color composite,  interferometric phase, coherence and single-polarization amplitude over Erta Ale,
<p float="left">
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/dualpol_erta_ale.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/dualpol_erta_ale.png" width="350" alt="Sentinel-1 dual-polarization amplitude color composite over Erta Ale.">
    </a>
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/phi_vv_erta_ale.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/phi_vv_erta_ale.png" width="350" alt="Sentinel-1 VV interferometric phase over Erta Ale.">
    </a>
    <br>
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/coh_vv_erta_ale.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/coh_vv_erta_ale.png" width="350" alt="Sentinel-1 VV coherence over Erta Ale.">
    </a>
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/amp_erta_ale.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/amp_erta_ale.png" width="350" alt="Sentinel-1 single-polarization amplitude over Erta Ale.">
    </a>
</p>
a demonstration of placing Earth observation data in geographic context by cropping Sentinel-1 amplitude and coherence and Sentinel-2 RGB imagery to arbitrary polygons, shown here using Berlin's boundary alongside OpenStreetMap,
<p float="left">
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/vz_2x2_demo.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/vz_2x2_demo.png" width="700" alt="Four-panel comparison over Berlin: Sentinel-1 amplitude (top left), Sentinel-1 coherence (top right), Sentinel-2 RGB (bottom left) and OpenStreetMap (bottom right).">
    </a>
</p>
and a comparison of Beta nought calibration (left) and radiometric terrain flattening (right) in Sentinel-1 dual-polarization color composites, showcasing both dual-pol visualization and terrain normalization.
<p float="left">
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/beta_small.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/beta_small.png" width="350" alt="Sentinel-1 dual-polarization color composite with Beta nought calibration.">
    </a>
    <a href="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/flattened_small.png" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/flattened_small.png" width="350" alt="Sentinel-1 dual-polarization color composite with radiometric terrain flattening.">
    </a>
</p>

Watch the [Sentinel-1 partial-product video demo](https://www.youtube.com/watch?v=XEcMni4UbuU) for an example of downloading and processing only the bursts intersecting an area of interest. Click the preview to watch on YouTube.
<p float="left">
    <a href="https://www.youtube.com/watch?v=XEcMni4UbuU" target="_blank">
        <img src="https://raw.githubusercontent.com/odhondt/eo_tools/main/data/partial_product_video.png" width="400" alt="Watch the Sentinel-1 partial-product video demo on YouTube.">
    </a>
</p>

## **New**

Sentinel-1 processing is faster through shared geometry across polarizations, optimized interpolation kernels, shared computation of InSAR outputs, and fewer intermediate compression steps. See the [processing optimization notes](https://github.com/odhondt/eo_tools/blob/main/CHANGELOG.md#processing-optimization) for details.

New Lanczos and truncated sinc interpolation kernels are available for SLC coregistration in the InSAR pipeline, with Lanczos now the default. Precomputed lookup tables avoid direct evaluation of kernel weights during remapping, keeping these higher-order kernels efficient.

**Upgrading from an earlier release?** Geocoding LUTs describe geometry and are shared across polarizations. They now use `lut_iw{iw}.tif` filenames. Regenerate your processing outputs, or manually rename one existing LUT per IW before reusing them with `skip_preprocessing=True`. See the [breaking changes and migration instructions](https://github.com/odhondt/eo_tools/blob/main/CHANGELOG.md#breaking-changes), including changes for custom preprocessing and geocoding workflows.

## Features

| Category | Features |
| --- | --- |
| Sentinel-1 InSAR | Compute phase, coherence and amplitudes with TOPS deramping, DEM-assisted coregistration, optional Enhanced Spectral Diversity and burst stitching. Process individual bursts or full products, with optional AOI clipping. |
| Sentinel-1 calibration and geocoding | Geocode SLC amplitudes with Beta or Sigma Nought calibration or radiometric terrain normalization. Build custom pipelines in SAR geometry and geocode their outputs using LUTs. |
| Sentinel-1 polarimetry | Compute dual-polarization H-Alpha decomposition and polarimetric covariance elements. |
| Sentinel-1 partial products | Download only consecutive SLC bursts intersecting an AOI, reducing download size and storage. SAFE-like `.partial.SAFE` products retain their AOI and available bursts, subswaths and polarizations, and work with the InSAR, SLC, H-Alpha and covariance processors. |
| Sentinel-2 | Geocode and mosaic tiles, write individual bands and create color composites such as natural color, CIR and SWIR. |
| DEM | Download, mosaic, crop and upsample publicly available elevation models for an AOI. |
| Output and visualization | Write geocoded Cloud Optimized GeoTIFFs (COGs); display local and remote rasters on Folium maps through TiTiler in the Docker environment, or plot them with xarray in conda notebooks. |
| Discovery and download | Search catalogs and download full products with EODAG; explore product footprints on a Folium map. |

Start with the [partial-product download tutorial](https://eo-tools.readthedocs.io/en/latest/s1-partial-product-download/) and [partial-product processing tutorial](https://eo-tools.readthedocs.io/en/latest/s1-partial-product-processing/), or browse the example notebooks in `notebooks/` (Docker) and `notebooks-cf/` (conda).

## Install & quick start

- The package comes in two flavors
    - A conda package that contains the main functionality (Sentinel-1 InSAR, Sentinel-2 tile mosaic and DEM download)
    - A docker version (for more advanced users) that additonally works with a TiTiler server for interactive visualization in the notebooks

### Conda install (recommended)

- It is recommended to first create a conda environment to avoid package conflicts
- You need to have `conda` installed (or `mamba` / `micromamba`)
- Then the package can be installed with these commands (replace `conda` by `mamba` or `micromamba` if needed):

```bash
conda create -n eo_tools
conda activate eo_tools
conda install conda-forge::eo-tools 
```

### Docker install

- It works as a dev container for VSCode. 
    - Clone the github repository into the location of your choice.
    - Volumes paths can (and should) be changed in `docker-compose.yml`.
    - After opening the main directory, VSCode should detect the devcontainer file and ask to build the container. Once the container is running, the example notebooks in the `notebooks` directory can be used.
- Alternatively, it should also be possible to start the container from the main directory with `docker-compose up -d` in a terminal and attach to the container with any editor supporting docker.

### Getting started

- Please make sure `jupyter` is installed in your environment
- Example jupyter notebooks demonstrate the different features
- For conda use the notebooks in the `notebooks-cf` directory of the github repository
- For docker use the notebooks in the `notebooks` directory of the github repository
- To be able to download products with EODAG on Copernicus Dataspace, a file named `eodag_config.yaml` containing credentials must be created. The file `eodag_config_example.yml` located in the repository root directory may be used for this purpose. Feel free to copy, rename and edit this file with your credentials. It is recommended to store the file in a secure location outside of the local repository.

### Documentation

Documentation is available on [Read the Docs](https://eo-tools.readthedocs.io/en/latest/).

## Notice

- This project was originally forked from: https://github.com/eo2cube/s1_processor/, however since 99% of the code is now original, I have detached the fork.
- Visualization functions are using TiTiler https://developmentseed.org/titiler/
- Full-product discovery and download use EODAG https://github.com/CS-SI/eodag
- Sentinel-1 partial-product discovery and download use the Copernicus Data Space Ecosystem STAC and S3 services
