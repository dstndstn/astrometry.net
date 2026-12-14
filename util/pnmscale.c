/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's pnmscale, supporting the command form
 used by solve-field:  pnmscale <scale-factor> <input-file>

 It scales binary PGM/PPM images using nearest-neighbour sampling.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pnmio.h"

int main(int argc, char** argv) {
    double scale;
    const char* fn = NULL;
    FILE* fin = stdin;
    FILE* fout = stdout;
    pnm_header_t hdr;
    int bytes, depth;
    size_t npix, data_size;
    unsigned char* data;
    int newW, newH;
    int x, y;

    if (argc < 2) {
        fprintf(stderr, "Usage: pnmscale <scale-factor> [pnm-file]\n");
        return 1;
    }
    scale = atof(argv[1]);
    if (scale <= 0.0) {
        fprintf(stderr, "pnmscale: scale factor must be positive\n");
        return 1;
    }
    if (argc > 2)
        fn = argv[2];

    if (fn && strcmp(fn, "-")) {
        fin = fopen(fn, "rb");
        if (!fin) {
            fprintf(stderr, "pnmscale: failed to open \"%s\"\n", fn);
            return 1;
        }
    }

    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "pnmscale: failed to read PNM header\n");
        return 1;
    }
    if ((hdr.type != 5 && hdr.type != 6) || hdr.maxval > 65535) {
        fprintf(stderr, "pnmscale: expected a binary PGM/PPM with maxval <= 65535\n");
        return 1;
    }

    depth = pnm_type_depth(hdr.type);
    bytes = pnm_maxval_bytes(hdr.maxval);
    npix = (size_t)hdr.width * (size_t)hdr.height;
    data_size = npix * (size_t)depth * (size_t)bytes;
    data = malloc(data_size ? data_size : 1);
    if (!data) {
        fprintf(stderr, "pnmscale: out of memory\n");
        return 1;
    }
    if (fread(data, 1, data_size, fin) != data_size) {
        fprintf(stderr, "pnmscale: failed to read PNM data\n");
        free(data);
        return 1;
    }
    if (fin != stdin)
        fclose(fin);

    newW = (int)(hdr.width * scale + 0.5);
    newH = (int)(hdr.height * scale + 0.5);
    if (newW < 1) newW = 1;
    if (newH < 1) newH = 1;

    if (pnm_write_header(fout, hdr.type, newW, newH, hdr.maxval)) {
        free(data);
        return 1;
    }

    for (y = 0; y < newH; y++) {
        int srcy = (int)(((double)y + 0.5) * hdr.height / newH);
        if (srcy < 0) srcy = 0;
        if (srcy >= hdr.height) srcy = hdr.height - 1;
        for (x = 0; x < newW; x++) {
            int srcx = (int)(((double)x + 0.5) * hdr.width / newW);
            int pixel_index;
            size_t src_off;
            if (srcx < 0) srcx = 0;
            if (srcx >= hdr.width) srcx = hdr.width - 1;
            pixel_index = srcy * hdr.width + srcx;
            src_off = (size_t)pixel_index * (size_t)depth * (size_t)bytes;
            fwrite(data + src_off, 1, (size_t)depth * (size_t)bytes, fout);
        }
    }
    free(data);
    return 0;
}
