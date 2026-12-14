/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A small C replacement for netpbm's pbmtopgm.  It accepts the same
 "<width> <height>" sampling arguments accepted by augment-xylist, but
 converts the PBM at 1:1 resolution to a binary PGM (P5) on stdout.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pnmio.h"

static int is_number(const char* s) {
    if (!s || !*s)
        return 0;
    while (*s) {
        if (!isdigit((unsigned char)*s))
            return 0;
        s++;
    }
    return 1;
}

int main(int argc, char** argv) {
    int argi = 1;
    const char* fn = NULL;
    FILE* fin = stdin;
    pnm_header_t hdr;
    int x, y;

    if (argc >= 3 && is_number(argv[1]) && is_number(argv[2])) {
        argi = 3;
    }
    if (argi < argc)
        fn = argv[argi];

    if (fn && strcmp(fn, "-")) {
        fin = fopen(fn, "rb");
        if (!fin) {
            fprintf(stderr, "pbmtopgm: failed to open \"%s\"\n", fn);
            return 1;
        }
    }

    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "pbmtopgm: failed to read PNM header\n");
        return 1;
    }
    if (hdr.type != 1 && hdr.type != 4) {
        fprintf(stderr, "pbmtopgm: expected a PBM (P1 or P4) input\n");
        return 1;
    }

    if (pnm_write_header(stdout, 5, hdr.width, hdr.height, 255))
        return 1;

    if (hdr.type == 4) {
        int rowbytes = (hdr.width + 7) / 8;
        unsigned char* row = malloc((size_t)rowbytes);
        unsigned char* out = malloc((size_t)hdr.width);
        if (!row || !out) {
            fprintf(stderr, "pbmtopgm: out of memory\n");
            return 1;
        }
        for (y = 0; y < hdr.height; y++) {
            if (fread(row, 1, (size_t)rowbytes, fin) != (size_t)rowbytes) {
                fprintf(stderr, "pbmtopgm: failed to read PBM data\n");
                return 1;
            }
            for (x = 0; x < hdr.width; x++) {
                int bit = (row[x / 8] >> (7 - (x % 8))) & 1;
                out[x] = bit ? 0 : 255;
            }
            fwrite(out, 1, (size_t)hdr.width, stdout);
        }
        free(row);
        free(out);
    } else {
        int c;
        for (y = 0; y < hdr.height; y++) {
            for (x = 0; x < hdr.width; x++) {
                do {
                    c = fgetc(fin);
                    if (c == '#') {
                        while ((c = fgetc(fin)) != EOF && c != '\n')
                            ;
                        if (c == EOF)
                            break;
                        continue;
                    }
                } while (c != EOF && isspace(c));
                if (c == EOF) {
                    fprintf(stderr, "pbmtopgm: unexpected end of PBM data\n");
                    return 1;
                }
                putchar(c == '1' ? 0 : 255);
            }
        }
    }

    if (fin != stdin)
        fclose(fin);
    return 0;
}
