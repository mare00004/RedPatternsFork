#include "hdf5_file.h"
#include "H5Apublic.h"
#include "H5Dpublic.h"
#include "H5Fpublic.h"
#include "H5Gpublic.h"
#include "H5Ipublic.h"
#include "H5Ppublic.h"
#include "H5Spublic.h"
#include "H5Tpublic.h"
#include "H5public.h"
#include "build_info.h"
#include "sim_types.h"
#include <hdf5.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RP_H5_FORMAT_VERSION 2

/*
 * Write an UNSIGNED INT attribute to an object.
 */
void writeU32Attr(hid_t loc_id, const char *name, unsigned int v) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(loc_id, name, H5T_STD_U32LE, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, H5T_NATIVE_UINT, &v);
    H5Aclose(attr);
    H5Sclose(space);
}

/*
 * Write an INT attribute to an object.
 */
void writeI64Attr(hid_t loc_id, const char *name, int v) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(loc_id, name, H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, H5T_NATIVE_INT, &v);
    H5Aclose(attr);
    H5Sclose(space);
}

/*
 * Write a DOUBLE attribute to an object.
 */
void writeF64Attr(hid_t loc_id, const char *name, double value) {
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(loc_id, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, H5T_NATIVE_DOUBLE, &value);
    H5Aclose(attr);
    H5Sclose(space);
}

/*
 * Write a fixed length STRING with `nchars` characters (withtout `\0`) attribute to an object.
 */
void writeFixedStrAttr(hid_t loc_id, const char *name, const char *value, size_t nchars) {
    // Create fixed size string attribute type
    hid_t type_id = H5Tcopy(H5T_C_S1);
    size_t str_len = nchars + 1; // Space for NULL terminator
    H5Tset_size(type_id, str_len);
    H5Tset_strpad(type_id, H5T_STR_NULLPAD);

    hid_t space_id = H5Screate(H5S_SCALAR);
    hid_t attr_id = H5Acreate2(loc_id, name, type_id, space_id, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr_id, type_id, value);

    H5Aclose(attr_id);
    H5Tclose(type_id);
    H5Sclose(space_id);
}

void writeStrAttr(hid_t dset, const char *name, const char *s) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, strlen(s) + 1);
    H5Tset_cset(t, H5T_CSET_UTF8);
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(dset, name, t, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, t, s);
    H5Aclose(attr);
    H5Sclose(space);
    H5Tclose(t);
}

hid_t createExtendableF64Dataset(
    hid_t loc_id,
    const char *name,
    int rank,
    const hsize_t *dims,
    const hsize_t *maxDims,
    const hsize_t *chunkDims) {
    hid_t space, dcpl, dset;

    space = H5Screate_simple(rank, dims, maxDims);
    dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, rank, chunkDims);
    dset = H5Dcreate2(loc_id, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);

    H5Pclose(dcpl);
    H5Sclose(space);
    return dset;
}

/*
 * Write the Simulation Configuration to the `file` mirroring the `SimConfig` tagged union.
 */
void writeConfig(hid_t file, const SimConfig *cfg) {
    hid_t g_config, g_run, g_model, g_variant, g_active;

    g_config = H5Gcreate2(file, "config", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    g_run = H5Gcreate2(g_config, "run", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    g_model = H5Gcreate2(g_config, "model", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    g_variant = H5Gcreate2(g_model, "variant", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    /* /config/run */
    writeU32Attr(g_run, "N", cfg->run.N);
    writeU32Attr(g_run, "NT", cfg->run.NT);
    writeF64Attr(g_run, "T", cfg->run.T);
    writeF64Attr(g_run, "DT", cfg->run.DT);
    writeF64Attr(g_run, "DZ", cfg->run.DZ);
    writeF64Attr(g_run, "storeTime", cfg->run.storeTime);
    writeF64Attr(g_run, "sysL", cfg->run.sysL);

    /* /config/model */
    writeFixedStrAttr(g_model, "modelType", (cfg->model.modelType == CONV) ? "CONV" : "TAYL", 4);
    if (cfg->model.gradientType == LINEAR) {
        writeFixedStrAttr(g_model, "gradientType", "LINEAR", 6);
        writeF64Attr(g_model, "gradient_low", cfg->model.gradientLow);
        writeF64Attr(g_model, "gradient_high", cfg->model.gradientHigh);
    } else if (cfg->model.gradientType == SIGMOID) {
        writeFixedStrAttr(g_model, "gradientType", "SIGMOID", 7);
    } else if (cfg->model.gradientType == LINEAR_FULL) {
        writeFixedStrAttr(g_model, "gradientType", "LINEAR_FULL", 11);
    } else {
        writeFixedStrAttr(g_model, "gradientType", "ZERO", 4);
    }
    writeF64Attr(g_model, "alpha", cfg->model.alpha);
    writeF64Attr(g_model, "beta", cfg->model.beta);
    writeStrAttr(g_model, "flux_mode", cfg->model.ridgeDisplacement ? "ridge_displacement" : "upwind");
    writeF64Attr(g_model, "psi_wall_contribution", cfg->model.psiWallContribution);
    writeStrAttr(g_model, "phiSource", strlen(cfg->model.initialPhiFile) > 0 ? cfg->model.initialPhiFile : "internal");

    if (cfg->model.modelType == CONV) {
        g_active = H5Gcreate2(g_variant, "conv", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        writeU32Attr(g_active, "kernelN", cfg->model.variant.Conv.kernelN);
        writeU32Attr(g_active, "subDiv", cfg->model.variant.Conv.subDiv);
        writeU32Attr(g_active, "M", cfg->model.variant.Conv.M);
        writeStrAttr(g_active, "kernelSource", strlen(cfg->model.variant.Conv.kernelFile) > 0 ? cfg->model.variant.Conv.kernelFile : "internal");
    } else {
        g_active = H5Gcreate2(g_variant, "tayl", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

        writeF64Attr(g_active, "NU", cfg->model.variant.Tayl.NU);
        writeF64Attr(g_active, "MU", cfg->model.variant.Tayl.MU);
    }

    H5Gclose(g_active);
    H5Gclose(g_variant);
    H5Gclose(g_model);
    H5Gclose(g_run);
    H5Gclose(g_config);
}

hid_t writeF64Vec(hid_t loc_id, const char *name, hsize_t n, const double *buf) {
    hid_t space, dset;
    hsize_t dims[1] = { n };

    space = H5Screate_simple(1, dims, NULL);
    dset = H5Dcreate2(loc_id, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);

    H5Sclose(space);

    return dset;
}

// Kernel sampling metadata must be scalar to avoid reading an array into one double.
static int readScalarAttr(hid_t group, const char *name, double *value) {
    if (H5Aexists(group, name) <= 0) {
        fprintf(stderr, "Missing required scalar attribute %s\n", name);
        return -1;
    }
    hid_t attr = H5Aopen(group, name, H5P_DEFAULT);
    if (attr < 0) {
        return -1;
    }
    hid_t space = H5Aget_space(attr);
    int status = -1;
    if (space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR &&
        H5Aread(attr, H5T_NATIVE_DOUBLE, value) >= 0) {
        status = 0;
    }
    if (space >= 0) {
        H5Sclose(space);
    }
    H5Aclose(attr);
    return status;
}

int loadConvKernelFile(const char *path, double **kernelValues, SimConfig *cfg) {
    hid_t file = -1;
    hid_t group = -1;
    hid_t dset = -1;
    hid_t space = -1;
    hsize_t dims[1] = { 0 };
    double *values = NULL;
    int status = -1;
    double dz = 0.0, spacing = 0.0, subDiv = 0.0;

    *kernelValues = NULL;

    file = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) {
        goto cleanup;
    }

    group = H5Gopen2(file, "/kernel", H5P_DEFAULT);
    if (group < 0 || readScalarAttr(group, "DZ", &dz) != 0 ||
        readScalarAttr(group, "spacing", &spacing) != 0 ||
        readScalarAttr(group, "subDiv", &subDiv) != 0) {
        goto cleanup;
    }
    if (!isfinite(dz) || !isfinite(spacing) || !isfinite(subDiv) ||
        dz <= 0.0 || spacing <= 0.0 || subDiv < 1.0 || floor(subDiv) != subDiv ||
        subDiv > INT_MAX / cfg->run.N ||
        fabs(dz - cfg->run.DZ) > 1e-10 * cfg->run.DZ ||
        fabs(spacing - dz / subDiv) > 1e-10 * spacing) {
        fprintf(stderr, "Kernel sampling must match simulation DZ=%.17g, with positive integer subDiv and spacing=DZ/subDiv\n", cfg->run.DZ);
        goto cleanup;
    }

    dset = H5Dopen2(file, "/kernel/values", H5P_DEFAULT);
    if (dset < 0) {
        goto cleanup;
    }

    space = H5Dget_space(dset);
    if (space < 0 || H5Sget_simple_extent_ndims(space) != 1) {
        goto cleanup;
    }

    if (H5Sget_simple_extent_dims(space, dims, NULL) < 0 || dims[0] == 0 ||
        dims[0] > INT_MAX || (dims[0] % 2) == 0) {
        goto cleanup;
    }

    values = (double *)malloc((size_t)dims[0] * sizeof(double));
    if (values == NULL) {
        goto cleanup;
    }

    if (H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) < 0) {
        goto cleanup;
    }

    *kernelValues = values;
    cfg->model.variant.Conv.kernelN = (int)dims[0];
    cfg->model.variant.Conv.subDiv = (int)subDiv;
    cfg->model.variant.Conv.M = cfg->run.N * (int)subDiv;
    cfg->model.variant.Conv.fineDZ = cfg->run.DZ / subDiv;
    values = NULL;
    status = 0;

cleanup:
    if (values != NULL) {
        free(values);
    }
    if (space >= 0) {
        H5Sclose(space);
    }
    if (dset >= 0) {
        H5Dclose(dset);
    }
    if (group >= 0) {
        H5Gclose(group);
    }
    if (file >= 0) {
        H5Fclose(file);
    }

    return status;
}

static int readAxis(hid_t file, const char *path, double *axis, int n) {
    hid_t dataset = H5Dopen2(file, path, H5P_DEFAULT);
    if (dataset < 0)
        return -1;
    hid_t space = H5Dget_space(dataset);
    int ok = space >= 0 && H5Sget_simple_extent_ndims(space) == 1 &&
             H5Sget_simple_extent_npoints(space) == n &&
             H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, axis) >= 0;
    if (space >= 0)
        H5Sclose(space);
    H5Dclose(dataset);
    return ok ? 0 : -1;
}

static int validateRidgeDisplacement(hid_t file, const double *phi, const double *rho, SimConfig *cfg) {
    const int N = cfg->run.N;
    const double dr = rho[1] - rho[0];
    const double *firstInteriorRow = phi + N;
    const double total = firstInteriorRow[N - 2] + firstInteriorRow[N - 1];
    const double psi = dr * total;
    if (!isfinite(psi)) {
        fprintf(stderr, "Ridge displacement requires a finite interior class total.\n");
        return -1;
    }

    hid_t group = H5Gopen2(file, "/phi", H5P_DEFAULT);
    if (group < 0)
        return -1;
    const char *wingAttrs[] = { "wing_z", "wing_r" };
    int wingless = 1;
    for (int i = 0; i < 2; ++i) {
        double wing;
        htri_t exists = H5Aexists(group, wingAttrs[i]);
        if (exists < 0 || (exists > 0 && (readScalarAttr(group, wingAttrs[i], &wing) != 0 || wing != 0.0)))
            wingless = 0;
    }
    double psiAvg;
    htri_t hasPsiAvg = H5Aexists(group, "PSI");
    int matchesPsiAvg = hasPsiAvg == 0 ||
                       (hasPsiAvg > 0 && readScalarAttr(group, "PSI", &psiAvg) == 0 &&
                        isfinite(psiAvg) && psiAvg >= 0.0 && fabs(psiAvg - psi) <= 1e-12 * psi);
    H5Gclose(group);
    if (!wingless) {
        fprintf(stderr, "Ridge displacement requires zero initial wings.\n");
        return -1;
    }

    for (int j = 0; j < N; ++j) {
        const int face = N - j;
        const double neutralDensity = 1115.0 - 30.0 * face / N;
        if (fabs(rho[j] - neutralDensity) > 1e-9 * dr) {
            fprintf(stderr, "Ridge displacement requires density rows aligned with their neutral faces.\n");
            return -1;
        }
        for (int i = 0; i < N; ++i) {
            if ((j == 0 || (i != face - 1 && i != face)) && phi[j * N + i] != 0.0) {
                fprintf(stderr, "Ridge displacement requires phi supported on the two cells at each interior neutral face.\n");
                return -1;
            }
        }
        if (j > 0) {
            const double rowTotal = phi[j * N + face - 1] + phi[j * N + face];
            if (!isfinite(rowTotal) || fabs(rowTotal - total) > 1e-12 * total) {
                fprintf(stderr, "Ridge displacement requires equal totals for all interior density classes.\n");
                return -1;
            }
        }
    }
    if (!matchesPsiAvg) {
        fprintf(stderr, "Ridge displacement requires each interior class total times DR to match PSI. Regenerate the input with ridge displacement enabled.\n");
        return -1;
    }
    cfg->model.psiWallContribution = 0.5 * psi;
    return 0;
}

int loadInitialPhiFile(const char *path, double **phiValues, double *rho, SimConfig *cfg) {
    int expectedN = cfg->run.N;
    double version, dr;
    hid_t file = -1;
    hid_t dset = -1;
    hid_t space = -1;
    hsize_t dims[2] = { 0, 0 };
    double *values = NULL;
    int status = -1;

    *phiValues = NULL;

    file = H5Fopen(path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) {
        goto cleanup;
    }

    if (readScalarAttr(file, "format_version", &version) != 0 || version != RP_H5_FORMAT_VERSION) {
        fprintf(stderr, "Unsupported initial-condition format. Regenerate the file with format version 2.\n");
        goto cleanup;
    }
    // Reuse the output buffer while checking the spatial axis.
    if (readAxis(file, "/phi/z", rho, expectedN) != 0)
        goto cleanup;
    for (int i = 0; i < expectedN; ++i) {
        if (!isfinite(rho[i]) || fabs(rho[i] - (i + 0.5) * cfg->run.DZ) > 1e-9 * cfg->run.DZ) {
            fprintf(stderr, "Initial z coordinates must match the cell-centered solver grid.\n");
            goto cleanup;
        }
    }
    if (readAxis(file, "/phi/rho", rho, expectedN) != 0)
        goto cleanup;
    dr = rho[1] - rho[0];
    for (int j = 1; j < expectedN; ++j) {
        if (!isfinite(dr) || dr <= 0 || !isfinite(rho[j]) || fabs(rho[j] - rho[j - 1] - dr) > 1e-9 * dr) {
            fprintf(stderr, "Initial density coordinates must be uniformly spaced and increasing.\n");
            goto cleanup;
        }
    }

    dset = H5Dopen2(file, "/phi/values", H5P_DEFAULT);
    if (dset < 0) {
        goto cleanup;
    }

    space = H5Dget_space(dset);
    if (space < 0 || H5Sget_simple_extent_ndims(space) != 2) {
        goto cleanup;
    }

    if (H5Sget_simple_extent_dims(space, dims, NULL) < 0 || dims[0] == 0 || dims[1] == 0 || dims[0] != dims[1] || dims[0] != (hsize_t)expectedN) {
        goto cleanup;
    }

    values = (double *)malloc((size_t)(dims[0] * dims[1]) * sizeof(double));
    if (values == NULL) {
        goto cleanup;
    }

    if (H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) < 0) {
        goto cleanup;
    }

    for (hsize_t i = 0; i < dims[0] * dims[1]; i++) {
        if (!isfinite(values[i]) || values[i] < 0.0) {
            fprintf(stderr, "Initial phi weights must be finite and nonnegative.\n");
            goto cleanup;
        }
    }
    if (cfg->model.ridgeDisplacement && validateRidgeDisplacement(file, values, rho, cfg) != 0)
        goto cleanup;

    *phiValues = values;
    values = NULL;
    status = 0;

cleanup:
    if (values != NULL) {
        free(values);
    }
    if (space >= 0) {
        H5Sclose(space);
    }
    if (dset >= 0) {
        H5Dclose(dset);
    }
    if (file >= 0) {
        H5Fclose(file);
    }

    return status;
}

void writeConvKernelData(hid_t file, const SimConfig *cfg, const double *convKernel, int convKernelN) {
    hid_t g_conv;
    hid_t dset;

    if (cfg->model.modelType != CONV || convKernel == NULL || convKernelN <= 0) {
        return;
    }

    g_conv = H5Gopen2(file, "/config/model/variant/conv", H5P_DEFAULT);
    if (g_conv < 0) {
        return;
    }

    dset = writeF64Vec(g_conv, "kernel_values", (hsize_t)convKernelN, convKernel);
    H5Dclose(dset);
    H5Gclose(g_conv);
}

void writeInitialPhiData(hid_t file, const SimConfig *cfg, const double *initialPhi) {
    hid_t g_config = -1;
    hid_t g_initial = -1;
    hid_t space = -1;
    hid_t dset = -1;
    hsize_t dims[2] = { 0, 0 };

    if (initialPhi == NULL) {
        return;
    }

    g_config = H5Gopen2(file, "/config", H5P_DEFAULT);
    if (g_config < 0) {
        return;
    }

    g_initial = H5Gcreate2(g_config, "initial_conditions", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g_initial < 0) {
        H5Gclose(g_config);
        return;
    }

    dims[0] = (hsize_t)cfg->run.N;
    dims[1] = (hsize_t)cfg->run.N;
    space = H5Screate_simple(2, dims, NULL);
    dset = H5Dcreate2(g_initial, "phi_values", H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, initialPhi);
    writeStrAttr(dset, "source", strlen(cfg->model.initialPhiFile) > 0 ? cfg->model.initialPhiFile : "internal");
    writeStrAttr(dset, "storage_order", "phi[rho_idx, z_idx]");
    writeStrAttr(dset, "units", "m3/kg");

    H5Dclose(dset);
    H5Sclose(space);
    H5Gclose(g_initial);
    H5Gclose(g_config);
}

/*
 * Create the hdf5 file with metadata, configuration data and fixed datasets, as well as the extendible datasets.
 */
int ts_create(
    TSWriter *w,
    const char *path,
    const SimConfig *cfg,
    const double *rho,
    const double *z,
    const double *initialPhi,
    const double *convKernel,
    int convKernelN) {
    int N = cfg->run.N;

    // Initialize Write
    memset(w, 0, sizeof(*w));
    w->t = 0;
    w->N = N;

    w->file = H5Fcreate(path, H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
    if (w->file < 0) {
        return -1;
    }

    writeU32Attr(w->file, "format_version", RP_H5_FORMAT_VERSION);
    hid_t input = H5Fopen(cfg->model.initialPhiFile, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (input < 0) {
        ts_close(w);
        return -1;
    }
    int spec_failed = H5Lexists(input, "run_spec", H5P_DEFAULT) > 0 &&
                      H5Ocopy(input, "run_spec", w->file, "run_spec", H5P_DEFAULT, H5P_DEFAULT) < 0;
    H5Fclose(input);
    if (spec_failed) {
        ts_close(w);
        return -1;
    }
    w->rho = rho;
    w->dz = cfg->run.DZ;
    w->dr = cfg->run.DR;
    // The fixed endpoint weights carry the neutral densities at both walls.
    w->wallMassPerArea = (1085.0 + 1115.0) * cfg->model.psiWallContribution * w->dz;
    hid_t diag = H5Gcreate2(w->file, "diagnostics", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    w->dsetVolume = createExtendableF64Dataset(diag, "rbc_volume_per_area", 1, (hsize_t[]){ 0 }, (hsize_t[]){ H5S_UNLIMITED }, (hsize_t[]){ 1024 });
    w->dsetMass = createExtendableF64Dataset(diag, "rbc_mass_per_area", 1, (hsize_t[]){ 0 }, (hsize_t[]){ H5S_UNLIMITED }, (hsize_t[]){ 1024 });
    H5Gclose(diag);
    if (w->dsetVolume < 0 || w->dsetMass < 0) {
        ts_close(w);
        return -1;
    }
    writeStrAttr(w->dsetVolume, "units", "m3/m2");
    writeStrAttr(w->dsetMass, "units", "kg/m2");
    writeStrAttr(w->file, "git_commit", RP_BUILD_GIT_COMMIT);
    writeStrAttr(w->file, "git_describe", RP_BUILD_GIT_DESCRIBE);

    // Store the time that the run.h5 file was created
    writeI64Attr(w->file, "created", (int64_t)time(NULL));

    /* /config */
    writeConfig(w->file, cfg);
    writeInitialPhiData(w->file, cfg, initialPhi);
    writeConvKernelData(w->file, cfg, convKernel, convKernelN);

    /* /time (extendable 1-D float64) */
    w->dsetTime = createExtendableF64Dataset(w->file, "time", 1, (hsize_t[]){ 0 }, (hsize_t[]){ H5S_UNLIMITED }, (hsize_t[]){ 1024 });
    writeStrAttr(w->dsetTime, "long_name", "time since simulation start");
    writeStrAttr(w->dsetTime, "units", "s");

    /* /cords */
    hid_t g_coords = H5Gcreate2(w->file, "coords", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    /* /cords/rho */
    hid_t rho_ds = writeF64Vec(g_coords, "rho", N, rho);
    writeStrAttr(rho_ds, "long_name", "density");
    writeStrAttr(rho_ds, "units", "kg/m3");
    writeU32Attr(rho_ds, "N", (unsigned int)N);
    H5Dclose(rho_ds);

    hid_t z_ds = writeF64Vec(g_coords, "z", N, z);
    writeStrAttr(z_ds, "long_name", "height in tube");
    writeStrAttr(z_ds, "units", "m");
    writeU32Attr(z_ds, "N", (unsigned int)N);
    H5Dclose(z_ds);

    double *zFace = malloc((N + 1) * sizeof(*zFace));
    if (zFace == NULL) {
        H5Gclose(g_coords);
        return -1;
    }
    for (int i = 0; i <= N; i++) {
        zFace[i] = i * cfg->run.DZ;
    }
    hid_t z_face_ds = writeF64Vec(g_coords, "z_face", N + 1, zFace);
    free(zFace);
    writeStrAttr(z_face_ds, "long_name", "height at finite-volume faces");
    writeStrAttr(z_face_ds, "units", "m");
    writeU32Attr(z_face_ds, "N", (unsigned int)(N + 1));
    H5Dclose(z_face_ds);

    H5Gclose(g_coords);

    /* /fields */
    hid_t g_fields = H5Gcreate2(w->file, "fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    /* /fields/phi -> extendable along T (T, N, N) of float64 */
    if (BITMAP_CONTAINS(cfg->run.store, PHI)) {
        w->dsetPhi = createExtendableF64Dataset(g_fields, "phi", 3, (hsize_t[]){ 0, N, N }, (hsize_t[]){ H5S_UNLIMITED, N, N }, (hsize_t[]){ 1, N, N });
        writeStrAttr(w->dsetPhi, "long_name", "time series of specific volume fraction of RBCs");
        writeStrAttr(w->dsetPhi, "units", "m3/kg");
        writeStrAttr(w->dsetPhi, "coordinates", "time rho z");
        writeStrAttr(w->dsetPhi, "storage_order", "phi[i*N + j] = phi(rho_i, z_j)");
    }

    /* /fields/psi -> extendable along T (T, N) of float64 */
    if (BITMAP_CONTAINS(cfg->run.store, PSI)) {
        w->dsetPsi = createExtendableF64Dataset(g_fields, "psi", 2, (hsize_t[]){ 0, N }, (hsize_t[]){ H5S_UNLIMITED, N }, (hsize_t[]){ 1, N });
        writeStrAttr(w->dsetPsi, "long_name", "time series of total volume fraction of RBCs");
        writeStrAttr(w->dsetPsi, "units", "total volume fraction (unit-less)");
        writeStrAttr(w->dsetPsi, "coordinates", "time z");
    }

    /* /fields/percoll -> extendable along T (T, N + 1) of float64 */
    if (BITMAP_CONTAINS(cfg->run.store, PERCOLL)) {
        w->dsetPercoll = createExtendableF64Dataset(g_fields, "percoll", 2, (hsize_t[]){ 0, N + 1 }, (hsize_t[]){ H5S_UNLIMITED, N + 1 }, (hsize_t[]){ 1, N + 1 });
        writeStrAttr(w->dsetPercoll, "long_name", "physical Percoll density p(z, t)");
        writeStrAttr(w->dsetPercoll, "definition", "percoll = p_fluid");
        writeStrAttr(w->dsetPercoll, "units", "g/L");
        writeStrAttr(w->dsetPercoll, "coordinates", "time z_face");
    }

    if (BITMAP_CONTAINS(cfg->run.store, FACE_VELOCITY)) {
        w->dsetFaceVelocity = createExtendableF64Dataset(g_fields, "face_velocity", 3, (hsize_t[]){ 0, N, N + 1 }, (hsize_t[]){ H5S_UNLIMITED, N, N + 1 }, (hsize_t[]){ 1, N, N + 1 });
        writeStrAttr(w->dsetFaceVelocity, "long_name", "time series of axial velocity at finite-volume faces");
        writeStrAttr(w->dsetFaceVelocity, "units", "m s-1");
        writeStrAttr(w->dsetFaceVelocity, "coordinates", "time rho z_face");
    }

    if (BITMAP_CONTAINS(cfg->run.store, FACE_FLUX)) {
        w->dsetFaceFlux = createExtendableF64Dataset(g_fields, "face_flux", 3, (hsize_t[]){ 0, N, N + 1 }, (hsize_t[]){ H5S_UNLIMITED, N, N + 1 }, (hsize_t[]){ 1, N, N + 1 });
        writeStrAttr(w->dsetFaceFlux, "long_name", "time series of axial flux at finite-volume faces");
        writeStrAttr(w->dsetFaceFlux, "units", "m4 kg-1 s-1");
        writeStrAttr(w->dsetFaceFlux, "coordinates", "time rho z_face");
    }

    H5Gclose(g_fields);

    return 0;
}

static int appendFaceField(hid_t dataset, hsize_t timeIndex, hsize_t N, const double *values) {
    const hsize_t faceCount = N + 1;
    hsize_t newSize[3] = { timeIndex + 1, N, faceCount };
    if (H5Dset_extent(dataset, newSize) < 0)
        return -1;

    hid_t fspace = H5Dget_space(dataset);
    hsize_t start[3] = { timeIndex, 0, 0 };
    hsize_t count[3] = { 1, N, faceCount };
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL);
    hid_t mspace = H5Screate_simple(3, count, NULL);
    const herr_t result = H5Dwrite(dataset, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT, values);
    H5Sclose(mspace);
    H5Sclose(fspace);
    return result < 0 ? -1 : 0;
}

static int appendScalar(hid_t dataset, hsize_t index, double value) {
    hsize_t size = index + 1, count = 1;
    if (H5Dset_extent(dataset, &size) < 0)
        return -1;
    hid_t space = H5Dget_space(dataset);
    hid_t scalar = H5Screate(H5S_SCALAR);
    int ok = H5Sselect_hyperslab(space, H5S_SELECT_SET, &index, NULL, &count, NULL) >= 0 &&
             H5Dwrite(dataset, H5T_NATIVE_DOUBLE, scalar, space, H5P_DEFAULT, &value) >= 0;
    H5Sclose(space);
    H5Sclose(scalar);
    return ok ? 0 : -1;
}

int ts_append(
    TSWriter *w,
    double t,
    StoreBitMap store,
    const double *phi,
    const double *psi,
    const double *p,
    const double *faceVelocity,
    const double *faceFlux) {
    const hsize_t N = w->N;

    if (BITMAP_CONTAINS(store, PHI)) {
        // Append one phi NxN array
        hsize_t newSize[3] = { w->t + 1, N, N };
        if (H5Dset_extent(w->dsetPhi, newSize) < 0)
            return -1;

        hid_t fspace = H5Dget_space(w->dsetPhi);
        hsize_t start[3] = { w->t, 0, 0 };
        hsize_t count[3] = { 1, N, N };
        H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL);

        hsize_t mdims[3] = { 1, N, N };
        hid_t mspace = H5Screate_simple(3, mdims, NULL);

        if (H5Dwrite(w->dsetPhi, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT, phi)) {
            H5Sclose(mspace);
            H5Sclose(fspace);
            return -1;
        }
        H5Sclose(mspace);
        H5Sclose(fspace);
    }

    if (BITMAP_CONTAINS(store, PSI)) {
        // Append one psi N array
        hsize_t newSize[2] = { w->t + 1, N };
        if (H5Dset_extent(w->dsetPsi, newSize) < 0)
            return -1;

        hid_t fspace = H5Dget_space(w->dsetPsi);
        hsize_t start[2] = { w->t, 0 };
        hsize_t count[2] = { 1, N };
        H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL);

        hsize_t mdims[2] = { 1, N };
        hid_t mspace = H5Screate_simple(2, mdims, NULL);

        if (H5Dwrite(w->dsetPsi, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT, psi)) {
            H5Sclose(mspace);
            H5Sclose(fspace);
            return -1;
        }
        H5Sclose(mspace);
        H5Sclose(fspace);
    }

    if (BITMAP_CONTAINS(store, PERCOLL)) {
        // Append one percoll N + 1 face array
        hsize_t newSize[2] = { w->t + 1, N + 1 };
        if (H5Dset_extent(w->dsetPercoll, newSize) < 0)
            return -1;

        hid_t fspace = H5Dget_space(w->dsetPercoll);
        hsize_t start[2] = { w->t, 0 };
        hsize_t count[2] = { 1, N + 1 };
        H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL);

        hsize_t mdims[2] = { 1, N + 1 };
        hid_t mspace = H5Screate_simple(2, mdims, NULL);

        if (H5Dwrite(w->dsetPercoll, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT, p)) {
            H5Sclose(mspace);
            H5Sclose(fspace);
            return -1;
        }
        H5Sclose(mspace);
        H5Sclose(fspace);
    }

    if (BITMAP_CONTAINS(store, FACE_VELOCITY) &&
        (faceVelocity == NULL || appendFaceField(w->dsetFaceVelocity, w->t, N, faceVelocity) != 0))
        return -1;

    if (BITMAP_CONTAINS(store, FACE_FLUX) &&
        (faceFlux == NULL || appendFaceField(w->dsetFaceFlux, w->t, N, faceFlux) != 0))
        return -1;

    double volume = 0, mass = 0;
    for (hsize_t i = 0; i < N; ++i)
        volume += psi[i];
    for (hsize_t j = 0; j < N; ++j) {
        double row = 0;
        for (hsize_t i = 0; i < N; ++i)
            row += phi[j * N + i];
        mass += w->rho[j] * row;
    }
    if (appendScalar(w->dsetVolume, w->t, volume * w->dz) ||
        appendScalar(w->dsetMass, w->t, mass * w->dz * w->dr + w->wallMassPerArea) ||
        appendScalar(w->dsetTime, w->t, t))
        return -1;

    w->t += 1;
    return 0;
}

void ts_postRunInfo(TSWriter *w, double runTime) {
    writeU32Attr(w->file, "runtime", (unsigned int)runTime);
}

void ts_close(TSWriter *w) {
    if (w->dsetPhi > 0)
        H5Dclose(w->dsetPhi);
    if (w->dsetPsi > 0)
        H5Dclose(w->dsetPsi);
    if (w->dsetPercoll > 0)
        H5Dclose(w->dsetPercoll);
    if (w->dsetFaceVelocity > 0)
        H5Dclose(w->dsetFaceVelocity);
    if (w->dsetFaceFlux > 0)
        H5Dclose(w->dsetFaceFlux);
    if (w->dsetVolume > 0)
        H5Dclose(w->dsetVolume);
    if (w->dsetMass > 0)
        H5Dclose(w->dsetMass);
    if (w->dsetTime > 0)
        H5Dclose(w->dsetTime);
    if (w->file > 0)
        H5Fclose(w->file);
}

#ifdef __cplusplus
}
#endif
