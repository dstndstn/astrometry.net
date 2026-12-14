/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's ppmtopgm.  Reads a binary PPM (P6) or
 PGM (P5) and writes a binary PGM (P5) to stdout.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pnmio.h"

int main(int argc, char** argv) {
    const char* fn = NULL;
    FILE* fin = stdin;
    pnm_header_t hdr;
    int bytes;
    size_t npixels;
    size_t i;

    if (argc > 1)
        fn = argv[1];
    if (fn && strcmp(fn, "-")) {
        fin = fopen(fn, "rb");
        if (!fin) {
            fprintf(stderr, "ppmtopgm: failed to open \"%s\"\n", fn);
            return 1;
        }
    }

    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "ppmtopgm: failed to read PNM header\n");
        return 1;
    }
    if ((hdr.type != 5 && hdr.type != 6) || hdr.maxval > 65535) {
        fprintf(stderr, "ppmtopgm: expected a binary PGM/PPM with maxval <= 65535\n");
        return 1;
    }

    bytes = pnm_maxval_bytes(hdr.maxval);
    npixels = (size_t)hdr.width * (size_t)hdr.height;

    if (pnm_write_header(stdout, 5, hdr.width, hdr.height, hdr.maxval))
        return 1;

    if (hdr.type == 5) {
        unsigned char buf[4096];
        size_t total = npixels * (size_t)bytes;
        while (total > 0) {
            size_t n = total < sizeof(buf) ? total : sizeof(buf);
            if (fread(buf, 1, n, fin) != n) {
                fprintf(stderr, "ppmtopgm: failed to read PGM data\n");
                return 1;
            }
            fwrite(buf, 1, n, stdout);
            total -= n;
        }
    } else {
        for (i = 0; i < npixels; i++) {
            unsigned int r, g, b, v;
            if (bytes == 1) {
                unsigned char s[3];
                if (fread(s, 1, 3, fin) != 3) {
                    fprintf(stderr, "ppmtopgm: failed to read PPM data\n");
                    return 1;
                }
                r = s[0]; g = s[1]; b = s[2];
            } else {
                unsigned char s[6];
                if (fread(s, 1, 6, fin) != 6) {
                    fprintf(stderr, "ppmtopgm: failed to read PPM data\n");
                    return 1;
                }
                r = ((unsigned)s[0] << 8) | s[1];
                g = ((unsigned)s[2] << 8) | s[3];
                b = ((unsigned)s[4] << 8) | s[5];
            }
            v = (r * 299U + g * 587U + b * 114U + 500U) / 1000U;
            if (bytes == 1) {
                unsigned char s = (unsigned char)v;
                fwrite(&s, 1, 1, stdout);
            } else {
                unsigned char s[2];
                s[0] = (unsigned char)(v >> 8);
                s[1] = (unsigned char)(v & 0xff);
                fwrite(s, 2, 1, stdout);
            }
        }
    }

    if (fin != stdin)
        fclose(fin);
    return 0;
}
