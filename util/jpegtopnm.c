/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's jpegtopnm, used by solve-field when a
 JPEG background image is requested.  It writes a binary PPM (P6) to stdout.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cairoutils.h"

int main(int argc, char** argv) {
    const char* fn = NULL;
    int i;
    int W = 0, H = 0;
    unsigned char* img;
    int npix;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-quiet") == 0 || strcmp(argv[i], "--quiet") == 0)
            continue;
        fn = argv[i];
    }

    img = cairoutils_read_jpeg(fn ? fn : "-", &W, &H);
    if (!img) {
        fprintf(stderr, "jpegtopnm: failed to decode JPEG\n");
        return 1;
    }

    fprintf(stdout, "P6\n%i %i\n255\n", W, H);
    npix = W * H;
    for (i = 0; i < npix; i++) {
        unsigned char rgb[3];
        rgb[0] = img[4 * i + 0];
        rgb[1] = img[4 * i + 1];
        rgb[2] = img[4 * i + 2];
        if (fwrite(rgb, 1, 3, stdout) != 3) {
            fprintf(stderr, "jpegtopnm: failed to write output\n");
            free(img);
            return 1;
        }
    }
    free(img);
    return 0;
}
