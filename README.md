# Red Patterns

## Overview

<!-- Add the simulation overview here. -->

Fork of the original [RedPatterns](https://github.com/FelixMaurer/RedPatterns) repository.

## Installation

You can pull a Docker image with the solver already built, or build the solver
from source with CMake. Both options need an NVIDIA GPU and a compatible driver
to run simulations.

### Docker

On Linux, install Docker Engine, an NVIDIA driver compatible with the image's
CUDA 12.8 runtime, and the NVIDIA Container Toolkit. Follow NVIDIA's guide to
configure Docker for GPU access. The image supplies the CUDA runtime and HDF5,
so a host CUDA toolkit installation is unnecessary. For Docker Desktop on
Windows, use the WSL 2 backend and follow Docker's GPU setup instructions.
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) ·
[CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/) ·
[Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/)

Choose a published tag and replace `YOUR_TAG` below. The project tags images
by revision. [Docker Hub tags](https://hub.docker.com/r/mare00004/cuda-hdf5-dev/tags)

```bash
IMAGE=mare00004/cuda-hdf5-dev:YOUR_TAG
docker pull "$IMAGE"
docker run --rm --gpus all "$IMAGE" nvidia-smi
```

Open an interactive shell with the current directory mounted at `/data`.
Files written under `/data` are available on the host after the container exits.

```bash
docker run --rm -it --gpus all --volume "$PWD:/data" --workdir /data "$IMAGE" /bin/bash
```

The [Dockerfile](Dockerfile) targets CUDA architectures `70`, `80`, and `86`
by default. To build an image for a specific architecture, pass `CUDA_ARCH` and
set `IMAGE` to the new tag. This example targets an RTX 5070.

```bash
docker build --build-arg CUDA_ARCH=120 -t red-patterns:sm120 .
IMAGE=red-patterns:sm120
```

### Build from source

For a manual installation on Linux or WSL, install:

- A CUDA toolkit with `nvcc`, CUDA headers and libraries, and compatible host C
  and C++ compilers. The supplied environment uses CUDA 12.8 and GCC/G++ 14.
  [NVIDIA CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- CMake 3.24 or newer for the commands below, and Make for the repository
  presets. [CMake CUDA architecture options](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)
- HDF5 development headers and the C and high-level C libraries. The supplied
  environment uses HDF5 1.14. [The HDF Group downloads](https://www.hdfgroup.org/download-hdf5/)

Alternatively, install Mamba and create the toolchain environment from
[`environment.yml`](environment.yml). Keep it active when configuring, building,
and running the resulting binary. [Mamba installation](https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html)

```bash
mamba env create -f environment.yml
mamba activate cuda-dev
```

Use the `release` preset for an optimized solver or `dev-debug` for debugging
with CUDA debug symbols. Both presets target architecture `86` by default.
Append `-DCMAKE_CUDA_ARCHITECTURES=120` to the configure command for an RTX 5070,
or use `-DCMAKE_CUDA_ARCHITECTURES=native` to target the GPUs visible on the
build machine. [Build presets](CMakePresets.json)

```bash
cmake --preset release
cmake --build --preset release --parallel
# Binary at build/release/red-patterns

cmake --preset dev-debug
cmake --build --preset debug --parallel
# Binary at build/dev-debug/red-patterns
```

For a build without presets, use `cmake -S . -B build` and
`cmake --build build --parallel`. The binary is `build/red-patterns`.

If CMake can't find CUDA or HDF5, add the relevant option to the configure
command. `CMAKE_CUDA_COMPILER` takes the full path to `nvcc`. `HDF5_ROOT` takes
the HDF5 installation prefix, which contains the headers and libraries.

```bash
cmake --preset release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DHDF5_ROOT=/opt/hdf5
```

### Python and Marimo

Install uv and use it from the repository root to create the Python 3.12+
project environment from `uv.lock`. The project environment includes Marimo
and the local `red_patterns` package. [uv installation options](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked
uv run marimo edit analysis/workbench.py
```

Use `uv run` for the project notebooks so their imports resolve from the
project environment. Marimo's `--sandbox` uses a separate environment.

The [solver image](Dockerfile) ships uv and a Python environment for running
simulations and batch analysis. For Marimo, you can use the host environment
above and open results from a mounted directory. To serve an analysis notebook
from the solver image, mount the checkout and install the full project
environment into a container-local path.

```bash
docker run --rm -it --volume "$PWD:/workspace" --workdir /workspace \
  --publish 127.0.0.1:2718:2718 \
  --env UV_PROJECT_ENVIRONMENT=/tmp/red-patterns-venv "$IMAGE" \
  /bin/bash -c 'uv sync --locked && uv run marimo edit analysis/analyze_sweep.py --headless --host 0.0.0.0 --port 2718'
```

Open the tokenized localhost URL printed by Marimo. The notebook sees files
under `/workspace`, including sweep directories inside the mounted checkout.
[Marimo in Docker](https://docs.marimo.io/guides/deploying/deploying_docker/)

## Running a simulation

### From the command line

Run `./build/release/red-patterns --help` for a source build, or run
`docker run --rm "$IMAGE" red-patterns --help` for the container. Choose
one model mode and provide a version 2 initial-field HDF5 file generated with
the same grid size. Use `sim.write_inputs` to generate the input files.
Create the output directory before launching the CLI and use a fresh directory
for each run.

For a Taylor run from a source build, assuming `inputs/phi.h5` was generated
with `N=64`:

```bash
mkdir -p out/taylor
./build/release/red-patterns --use-taylor --NU=-4e-30 --MU=-4e-37 \
  --N=64 --T=1 --DT=0.005 --storeTime=0.1 --gradient=linear-full \
  --phi-file=inputs/phi.h5 --out-dir=out/taylor
```

Run the same inputs through Docker from the repository root:

```bash
mkdir -p out/taylor-docker
docker run --rm --gpus all --volume "$PWD:/data" --workdir /data "$IMAGE" \
  red-patterns --use-taylor --NU=-4e-30 --MU=-4e-37 \
  --N=64 --T=1 --DT=0.005 --storeTime=0.1 --gradient=linear-full \
  --phi-file=inputs/phi.h5 --out-dir=out/taylor-docker
```

| Option                     | Meaning                                                                                                                                              |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--help`                   | Print usage and options.                                                                                                                             |
| `--phi-file=PATH`          | Required initial φ HDF5 file.                                                                                                                        |
| `--N=N`                    | Number of height cells and density bins. Use an even integer of at least 32 that matches the input file. Default `256`.                              |
| `--T=SECONDS`              | Total simulated time. Default `1200`.                                                                                                                |
| `--DT=SECONDS`             | Integration time step. Default `0.005`.                                                                                                              |
| `--storeTime=SECONDS`      | Time between saves. Default `2.5`.                                                                                                                   |
| `--gradient=MODE`          | Percoll density profile. Use `linear` (default), `sigmoid`, `zero`, or `linear-full`. `zero` disables buoyancy.                                      |
| `--gradient-low=VALUE`     | Upper-wall Percoll density for `linear`, in kg/m³. Default `1070`.                                                                                  |
| `--gradient-high=VALUE`    | Lower-wall Percoll density for `linear`, in kg/m³. Default `1130`.                                                                                  |
| `-o`, `--out-dir=DIR`      | Existing directory for `run.h5`. Defaults to the current directory.                                                                                  |
| `-s`, `--store=FIELD`      | Repeat to add `phi`, `psi`, `percoll`, `face-velocity`, or `face-flux`. Defaults to `phi` and `psi`. Use `--store=none` first to clear the defaults. |
| `-c`, `--use-convolution`  | Use the convolution integral. Requires `--kernel-file`.                                                                                              |
| `--kernel-file=PATH`       | HDF5 file containing the convolution kernel and its sampling metadata.                                                                               |
| `-t`, `--use-taylor`       | Use the Taylor approximation. Requires `--NU` and `--MU`.                                                                                            |
| `--NU=VALUE`, `--MU=VALUE` | Finite Taylor interaction coefficients ν and μ.                                                                                                      |
| `--ridge-displacement`     | Taylor-only fixed-pair displacement flux. Requires `--gradient=linear-full` and a wingless two-cell ridge.                                           |

For `linear`, height increases from the lower wall at `z = 0` to the upper
wall at `z = sysL = 0.07 m`. The two options set the plateau densities at
these walls and scale the slope of the central section with the density
difference. You can override either value independently. Both densities must
be finite and positive, and the low value must be at most the high value.
Equal values give a flat Percoll profile with buoyancy still active. The
resolved densities are saved as `gradient_low` and `gradient_high` attributes
in `/config/model`.

Convolution kernel files must include scalar attributes `DZ`, `subDiv`, and
`spacing` on the `/kernel` group. `DZ` must match `0.07 / N`, `subDiv` must be
a positive integer, and `spacing` must equal `DZ / subDiv`. Regenerate older
kernels that lack these attributes.

The solver exits with a nonzero status if a step violates the local
positivity/CFL bound or produces a nonfinite field or flux. Try a smaller
`--DT` in a fresh output directory. The solver leaves negative values
unclipped so a failed step cannot silently add mass.

### From Python

Use `analysis/workbench.py` for an interactive local run, or define the same
simulation in Python. Save this example as `run_sim.py` and run it with
`uv run python run_sim.py` from the repository root.

```python
from red_patterns import sim

simulation = sim.Simulation(
    grid=sim.Grid(n=64),
    timing=sim.Timing(duration=1, dt=0.005, save_interval=0.1),
)
path = simulation.run_local("out/gaussian", binary="build/release/red-patterns")
print(path)
```

In the interactive Docker shell, use `binary="/bin/red-patterns"` and run the
script with `python run_sim.py` using the image's preinstalled environment. To
prepare only the inputs for a CLI run, use `sim.write_inputs(simulation, "inputs")`.
It writes `phi.h5`, `run_spec.json`, and, for a convolution model, `kernel.h5`.
Use `sim.cli_args` to inspect the command assembled from those inputs.

For the JSON format shared by Python and `analysis/gen-params.py`, see the
[run specification schema](analysis/README.md#run-specification-schema).

## Output files

The solver writes `run.h5` in the output directory. HDF5 organizes data in
**groups**, which work like directories, and **datasets**, which hold named
arrays or scalars. **Attributes** attach metadata such as units, configuration
values, and the format version. Fields, coordinates, times, and diagnostics use
float64. The time series datasets are chunked and grow along their first axis
as frames are saved. [HDF5 Field Guide](https://support.hdfgroup.org/documentation/hdf5/latest/)

The root attribute `format_version=2` identifies the current initial-field
and result format. Root attributes also record the solver's Git revision
(where available) and file creation time. Regenerate older inputs and write
new results into a fresh directory.

### `run.h5` layout

Here `T` is the number of saved frames and `N` is the grid size. Dataset axes
are listed in storage order.

| Path                                       | Shape           | Contents                                                                                                                                                     |
| ------------------------------------------ | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/config/run`, `/config/model`             | Groups          | Attributes for timing, grid, gradient and solver settings. Model-specific attributes are under `/config/model/variant/conv` or `/config/model/variant/tayl`. |
| `/config/initial_conditions/phi_values`    | `(N, N)`        | Initial φ on the density and height grid.                                                                                                                    |
| `/config/model/variant/conv/kernel_values` | `(K,)`          | The `K` sampled values of the convolution kernel.                                                                                                            |
| `/run_spec`                                | Scalar string   | Validated JSON run specification, copied when present in the initial-field file.                                                                             |
| `/time`                                    | `(T,)`          | Saved times in seconds.                                                                                                                                      |
| `/coords/rho`                              | `(N,)`          | Density bins in kg/m³.                                                                                                                                       |
| `/coords/z`                                | `(N,)`          | Height cell centers in metres, `(i + 1/2) DZ`.                                                                                                               |
| `/coords/z_face`                           | `(N + 1,)`      | Height cell faces in metres, `f DZ`, including both boundaries.                                                                                              |
| `/fields/phi`                              | `(T, N, N)`     | RBC volume fraction per unit density (m³/kg). Axes are time, rho, z.                                                                                         |
| `/fields/psi`                              | `(T, N)`        | RBC volume fraction. Axes are time, z.                                                                                                                       |
| `/fields/percoll`                          | `(T, N + 1)`    | Physical Percoll density in g/L. Axes are time, z_face.                                                                                                      |
| `/fields/face_velocity`                    | `(T, N, N + 1)` | Axial velocity in m/s. Axes are time, rho, z_face.                                                                                                           |
| `/fields/face_flux`                        | `(T, N, N + 1)` | Axial flux in m⁴/(kg·s). Axes are time, rho, z_face.                                                                                                         |
| `/diagnostics/rbc_volume_per_area`         | `(T,)`          | Full-tube RBC volume per area (m³/m²).                                                                                                                       |
| `/diagnostics/rbc_mass_per_area`           | `(T,)`          | Full-tube RBC mass per area (kg/m²).                                                                                                                         |

For one frame, `psi = drho * phi.sum(axis=0)`. The density coordinates come
from the initial-field file and must be uniformly spaced. Use
`--store=none --store=psi` for marginal-only fields, or `--store=none` for
diagnostics and coordinates at every saved time without any field time series.

### Inspect a result

Open a file in [myHDF5](https://myhdf5.hdfgroup.org/) to browse its groups,
datasets, and attributes. The HDF5 package in the Mamba environment also
provides the command-line tools `h5ls` and `h5dump`.

```bash
h5ls -r out/taylor/run.h5
h5dump -H out/taylor/run.h5
h5dump -d /time out/taylor/run.h5
```

Use `analysis/analyze_single_run.py` for the simulation plots and diagnostics.
See the [analysis README](analysis/README.md) for the other notebooks.

## Workflows

### For UdS Members

#### Connecting to Cluster and submitting Jobs

If you are a member of UdS and have access to the SIC GPU Cluster, then you can use the following workflow

1.  You can access the HTCondor submission node only from within the university network. Normally you need to be on campus or use CiscoAnyConnect as a VPN, but you can do the same from the commandline with `sudo openconnect asa1.uni-saarland.de --user <user> --authgroup "UdS"`
2.  Then you can connect to the submission node via SSH with `ssh <user>@conduit.hpc.uni-saarland.de`. You will need your passphrase for your ssh-key and your user password.
3.  After that you can create a new directory and copy the `sweep.submit` file, the `run-sim.sh` script and, if you want, the `submit-sweep.sh` helper script from the `cluster/` directory to the cluster. To copy a single file to the cluster (without a gui) you can use `scp`, while connected to your **local** machine: `scp <path-to-file> <user>@<remote>:<path-on-remote>`. You can also mount a remote directory to your local machine with `sshfs <user>@<remote>:<path-on-remote> <path-on-local>`. Don't forget to unmount it later with `fusermount3 -u <path-on-local>`.
4.  Generate `runs.jsonl` and `run_ids.txt` with `analysis/gen-params.py`.
5.  Run `cluster/submit-sweep.sh path/to/sweep IMAGE_TAG` from the repository root.
6.  To check if the jobs are running correctly use `condor_q <cluster-id>` or `condor_q -nobatch <cluster-id>.<process-id>` to check the status of a specific job.
7.  If you want to see the `stdout` of a job run `condor_tail -f <cluster-id>.<process-id>`.

At the end of a jobs execution the logs and simulation data will be copied to the `RUN_DIR`, which is by default the same directory where the `sweep.submit` file livess

Read the analysis and cluster instructions for the table API, notebook entry
points and headless Parquet commands. [Analysis](analysis/README.md) · [Cluster](cluster/README.md)
