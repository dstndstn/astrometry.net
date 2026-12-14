/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's pnmfile, sufficient for the format
 detection performed by augment-xylist.
 */

#include <stdio.h>
#include <string.h>

#include "pnmio.h"

int main(int argc, char** argv) {
    const char* fn = NULL;
    const char* name;
    FILE* fin = stdin;
    pnm_header_t hdr;
    int depth;
    char kind;
    const char* mode;

    if (argc > 1)
        fn = argv[1];

    if (fn && strcmp(fn, "-")) {
        fin = fopen(fn, "rb");
        if (!fin) {
            fprintf(stderr, "pnmfile: failed to open \"%s\"\n", fn);
            return 1;
        }
        name = fn;
    } else {
        name = "<stdin>";
    }

    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "pnmfile: failed to read PNM header from \"%s\"\n", name);
        if (fin != stdin)
            fclose(fin);
        return 1;
    }
    if (fin != stdin)
        fclose(fin);

    depth = pnm_type_depth(hdr.type);
    if (hdr.type == 1 || hdr.type == 4)
        kind = 'B';
    else if (depth == 3)
        kind = 'P';
    else
        kind = 'G';
    mode = pnm_type_binary(hdr.type) ? "raw" : "plain";

    printf("%s:       P%cM %s, %i by %i", name, kind, mode,
           hdr.width, hdr.height);
    if (hdr.type != 1 && hdr.type != 4)
        printf("  maxval %i", hdr.maxval);
    printf("\n");
    return 0;
}
