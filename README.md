# Red Patterns

A Fork of the original [RedPatterns](https://github.com/FelixMaurer/RedPatterns) repository.

## Installation

You can build the simulation from source using [CMake](https://cmake.org/) or download a [docker container](https://www.docker.com/resources/what-container/) with the built binary and all the needed dependencies at [this](https://hub.docker.com/repository/docker/mare00004/cuda-hdf5-dev/general) link.

### Python analysis tools

The analysis helpers and sweep runner are local Python packages. Install the
project environment once before running notebooks, analysis CLIs, tests, or
sweep tooling:

```bash
uv sync
```

Run commands through that environment, for example `uv run marimo edit
analysis/workbench.py` or `uv run python -m pytest`.

Do not add Marimo's `--sandbox` flag to project notebooks: sandbox mode creates
a separate environment from their inline metadata and cannot install this
repository's local `red_patterns` package from PyPI.

### Building from Source

You need to have the following dependencies installed to run the simulation.

- [CMake](https://cliutils.gitlab.io/modern-cmake/chapters/intro/installing.html) Version >=3.15
- [CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [HDF5](https://www.hdfgroup.org/download-hdf5/)

You can either install those manually or via [mamba](https://mamba.readthedocs.io/en/latest/) with the given `environment.yml` file:

```bash
mamba env create -f environment.yml  # only when creating the environment
mamba activate cuda-dev
```

Keep `cuda-dev` active while configuring and compiling so CUDA uses the
environment's compatible host compiler and HDF5 libraries. Java is not required;
the build discovers only the HDF5 C and high-level libraries.

To build the project run:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --parallel
```

This builds `build/red-patterns` for an RTX 5070 (`120`). Use `86` for Ampere
GPUs, or choose the architecture of your target GPU. The `release` and
`dev-debug` presets default to `86`; override that with
`-DCMAKE_CUDA_ARCHITECTURES=120` when configuring for an RTX 5070.
If you do not have CUDA (or nvcc) and HDF5 on your `PATH`, tell CMake where they live:

```bash
mkdir build
cd build

cmake .. \
    -DCMAKE_CUDA_COMPILER=<path-to-nvcc> \
    -DHDF5_ROOT=<path-to-hdf5-installation>

cmake --build .
```

The paths should look something like this:

- CUDA: `*/cuda-<version>/bin/nvcc`
- HDF5: `*/HDF5/build/HDF5_Group/HDF5/<version>`

And if you want to compile for a different GPU architecture you need to add the flag `-DCMAKE_CUDA_ARCHITECTURES=<arch>`. The general build command looks like this:

```bash
mkdir build
cd build

cmake .. \
    -DCMAKE_CUDA_ARCHITECTURES=<arch> \
    -DCMAKE_CUDA_COMPILER=<path-to-nvcc> \
    -DHDF5_ROOT=<path-to-hdf5-installation>

cmake --build .
```

## Running

In order to run the simulation you will need to have a CUDA capable GPU on your system. You can check this with `nvidia-smi`.

You can change the following parameters for the simulation via the command line:

- $N = ...$ ...
- ...

Any parameter you don't change will take on one of the following default parameters:

- ...

Theoretically you could run the simulation without any parameters with `./red-patterns` (from within `./build`). Or you could only selectively overwrite the paramters that you actually want to change.

To get a list of all the options you can change run `./red-patterns --help`. This will print:

```
Explanation TODO

Usage:
         red-patterns [COMMON...]
         red-patterns  -c|--use-convolution [COMMON...]
         red-patterns  -t|--use-taylor --NU=<double> --MU=<double> [COMMON...]

COMMON:
        --T=<double>              total simulation time in seconds
        --DT=<double>             time increment in seconds
        --NO=<int>                time steps between saves
        --gradient=linear|sigmoid Pressure gradient
        --U=<double>              RBC effective interaction energy in Joule
        --PSI=<double>            RBC average volume fraction
        -o, --out-dir=<file>      directory where simulation data is stored
CONVOLUTION:
        -c, --use-convolution     use convolution integral
TAYLOR:
        -t, --use-taylor          use taylor approximation
        --NU=<double>             interaction nu
        --MU=<double>             interaction mu
```

## Analyzing the Output

The solver stops with a nonzero exit status if a step violates the local
positivity/CFL bound or produces a nonfinite field or flux. Reduce `--DT` and
rerun; negative values are not clipped, so failed steps cannot silently add mass.

Convolution kernel files must include scalar `/kernel` attributes `DZ`,
`subDiv`, and `spacing`. `DZ` must match the simulation's `0.07 / N`, and
`spacing` must equal `DZ / subDiv`. The solver uses the file's positive integer
`subDiv`. Regenerate older files without sampling metadata using the kernel
exporter before running them.

The result of running the simulation with a given set of parameters will be a single [HDF5] file called `run.h5` stored inside the folder given by `--out-dir`. This file contains the data produced by the simulation as well as all the configuration to reproduce the data. That means as long as you have the `run.h5` file you can easily reproduce any simulation later by:

1. Getting the commit hash
2. Cloning the [repository]()
3. Building the simulation and rerunning it with the same parameters using `... hdf5 get arg_line attribute ...`

[HDF5] has well supported libraries so you can analyize the data yourself, but this repository also contains a couple of notebooks that might be helpful. See [???]

The structure of the HDF5 file is:

| Dataset | Shape | Coordinates |
| --- | --- | --- |
| `/time` | `(T,)` | saved times in seconds |
| `/coords/rho` | `(N,)` | density bins |
| `/coords/z` | `(N,)` | cell centers, `(i + 1/2) DZ` |
| `/coords/z_face` | `(N + 1,)` | cell faces, `f DZ`, including both boundaries |
| `/fields/phi` | `(T, N, N)` | time, rho, z |
| `/fields/psi` | `(T, N)` | time, z |
| `/fields/percoll` | `(T, N + 1)` | time, z_face; physical density in g/L |
| `/fields/face_velocity` | `(T, N, N + 1)` | time, rho, z_face |
| `/fields/face_flux` | `(T, N, N + 1)` | time, rho, z_face |

Fields are saved according to the selected `--store` options. All Percoll
profiles are evaluated directly at faces and used there by the flux calculation.
Older files store Percoll at the `N` cell centers; the workbench supports both
layouts. New files identify its coordinates as `time z_face`.

## Workflows

### For UdS Members

#### Connecting to Cluster and submitting Jobs

If you are a member of UdS and have access to the SIC GPU Cluster, then you can use the following workflow

1.  You can access the HTCondor submission node only from within the university network. Normally you need to be on campus or use CiscoAnyConnect as a VPN, but you can do the same from the commandline with `sudo openconnect asa1.uni-saarland.de --user <user> --authgroup "UdS"`
2.  Then you can connect to the submission node via SSH with `ssh <user>@conduit.hpc.uni-saarland.de`. You will need your passphrase for your ssh-key and your user password.
3.  After that you can create a new directory and copy the `sweep.submit` file, the `run-sim.sh` script and, if you want, the `submit-sweep.sh` helper script from the `cluster/` directory to the cluster. To copy a single file to the cluster (without a gui) you can use `scp`, while connected to your **local** machine: `scp <path-to-file> <user>@<remote>:<path-on-remote>`. You can also mount a remote directory to your local machine with `sshfs <user>@<remote>:<path-on-remote> <path-on-local>`. Don't forget to unmount it later with `fusermount3 -u <path-on-local>`.
4.  Then you have to create a `params.txt` file on the server. An example `paramters.txt` file can be found in the repository. For each job you specify all the CLI arguments on a single line.
5.  To submit all the jobs run `condor_submit sweep.submit` or use the helper script `submit-sweep.sh`. This prints your `<cluster-id>`.
6.  To check if the jobs are running correctly use `condor_q <cluster-id>` or `condor_q -nobatch <cluster-id>.<process-id>` to check the status of a specific job.
7.  If you want to see the `stdout` of a job run `condor_tail -f <cluster-id>.<process-id>`.

At the end of a jobs execution the logs and simulation data will be copied to the `RUN_DIR`, which is by default the same directory where the `sweep.submit` file livess

#### Copying the data back

Use:

```bash
rsync
```

#### Or analyzing it directely on the server

...

### For anyone

...

## Explanation

...
