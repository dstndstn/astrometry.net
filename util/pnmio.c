/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pnmio.h"

static int pnm_read_token(FILE* fin, char* buf, size_t bufsize) {
    int c;
    size_t i;

    for (;;) {
        c = fgetc(fin);
        if (c == EOF)
            return -1;
        if (c == '#') {
            while ((c = fgetc(fin)) != EOF && c != '\n')
                ;
            continue;
        }
        if (isspace(c))
            continue;
        break;
    }

    i = 0;
    while (c != EOF && !isspace(c)) {
        if (i + 1 < bufsize)
            buf[i++] = (char)c;
        c = fgetc(fin);
    }
    buf[i] = '\0';

    /* Tolerate CRLF line endings after header tokens. */
    if (c == '\r') {
        int next = fgetc(fin);
        if (next != '\n' && next != EOF)
            ungetc(next, fin);
    }
    return 0;
}

static int pnm_read_int(FILE* fin, int* value) {
    char buf[64];
    char* end;
    long v;

    if (pnm_read_token(fin, buf, sizeof(buf)))
        return -1;
    v = strtol(buf, &end, 10);
    if (end == buf || *end != '\0')
        return -1;
    *value = (int)v;
    return 0;
}

int pnm_read_header(FILE* fin, pnm_header_t* hdr) {
    char magic[16];

    memset(hdr, 0, sizeof(*hdr));
    if (pnm_read_token(fin, magic, sizeof(magic)))
        return -1;
    if (strlen(magic) < 2 || magic[0] != 'P' ||
        magic[1] < '1' || magic[1] > '6')
        return -1;

    hdr->type = magic[1] - '0';
    if (pnm_read_int(fin, &hdr->width) ||
        pnm_read_int(fin, &hdr->height))
        return -1;

    if (hdr->type == 1 || hdr->type == 4) {
        hdr->maxval = 1;
    } else {
        if (pnm_read_int(fin, &hdr->maxval))
            return -1;
    }

    if (hdr->width <= 0 || hdr->height <= 0 || hdr->maxval <= 0)
        return -1;
    return 0;
}

int pnm_write_header(FILE* fout, int type, int width, int height, int maxval) {
    if (type == 1 || type == 4)
        return fprintf(fout, "P%i\n%i %i\n", type, width, height) < 0 ? -1 : 0;
    return fprintf(fout, "P%i\n%i %i\n%i\n", type, width, height, maxval) < 0 ? -1 : 0;
}

int pnm_type_depth(int type) {
    if (type == 3 || type == 6)
        return 3;
    return 1;
}

int pnm_type_binary(int type) {
    return type >= 4;
}

int pnm_maxval_bytes(int maxval) {
    if (maxval > 255)
        return 2;
    return 1;
}
