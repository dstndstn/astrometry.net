/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

#ifndef ASTROMETRY_PNMIO_H
#define ASTROMETRY_PNMIO_H

#include <stdio.h>

typedef struct {
    /* PNM type, 1..6 (P1..P6). */
    int type;
    int width;
    int height;
    int maxval;
} pnm_header_t;

/*
 Reads a PNM header (P1..P6) from fin.  Comments and whitespace are skipped.
 Returns 0 on success, -1 on error.
 */
int pnm_read_header(FILE* fin, pnm_header_t* hdr);

/*
 Writes a PNM header for type (1..6).
 Returns 0 on success, -1 on error.
 */
int pnm_write_header(FILE* fout, int type, int width, int height, int maxval);

/* Number of channels: 1 for PBM/PGM, 3 for PPM. */
int pnm_type_depth(int type);

/* Nonzero for binary PNM types (P4, P5, P6). */
int pnm_type_binary(int type);

/* Number of bytes per sample in binary files: 1 or 2. */
int pnm_maxval_bytes(int maxval);

#endif
