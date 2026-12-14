/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's pnmtopng, supporting binary PGM/PPM
 input.  It writes a PNG to stdout.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cairoutils.h"
#include "pnmio.h"

int main(int argc, char** argv) {
    const char* fn = NULL;
    FILE* fin = stdin;
    pnm_header_t hdr;
    int bytes, depth;
    size_t npix, i;
    unsigned char* in;
    unsigned char* rgba;

    if (argc > 1)
        fn = argv[1];
    if (fn && strcmp(fn, "-")) {
        fin = fopen(fn, "rb");
        if (!fin) {
            fprintf(stderr, "pnmtopng: failed to open \"%s\"\n", fn);
            return 1;
        }
    }

    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "pnmtopng: failed to read PNM header\n");
        return 1;
    }
    if ((hdr.type != 5 && hdr.type != 6) || hdr.maxval > 255) {
        fprintf(stderr, "pnmtopng: expected an 8-bit binary PGM/PPM\n");
        return 1;
    }
    depth = pnm_type_depth(hdr.type);
    bytes = pnm_maxval_bytes(hdr.maxval);
    npix = (size_t)hdr.width * (size_t)hdr.height;
    in = malloc(npix * (size_t)depth * (size_t)bytes);
    rgba = malloc(npix * 4);
    if (!in || !rgba) {
        fprintf(stderr, "pnmtopng: out of memory\n");
        return 1;
    }
    if (fread(in, 1, npix * (size_t)depth * (size_t)bytes, fin) !=
        npix * (size_t)depth * (size_t)bytes) {
        fprintf(stderr, "pnmtopng: failed to read PNM data\n");
        return 1;
    }
    if (fin != stdin)
        fclose(fin);

    for (i = 0; i < npix; i++) {
        if (depth == 3) {
            rgba[4 * i + 0] = in[3 * i + 0];
            rgba[4 * i + 1] = in[3 * i + 1];
            rgba[4 * i + 2] = in[3 * i + 2];
        } else {
            rgba[4 * i + 0] = in[i];
            rgba[4 * i + 1] = in[i];
            rgba[4 * i + 2] = in[i];
        }
        rgba[4 * i + 3] = 255;
    }

    if (cairoutils_stream_png(stdout, rgba, hdr.width, hdr.height)) {
        fprintf(stderr, "pnmtopng: failed to write PNG\n");
        free(in);
        free(rgba);
        return 1;
    }
    free(in);
    free(rgba);
    return 0;
}
