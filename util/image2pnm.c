/*
 # This file is part of the Astrometry.net suite.
 # Licensed under a 3-clause BSD style license - see LICENSE
 */

/*
 A C replacement for the Python image2pnm driver used by solve-field and
 augment-xylist.

 Supported inputs:
   - FITS images (converted with the C program an-fitstopnm)
   - binary and ASCII PNM images (P2/P3/P5/P6)
   - JPEG images (decoded with libjpeg via cairoutils)
   - PNG images (decoded with libpng via cairoutils)
   - gzip/bzip2 compressed files wrapping any of the above
   - GIF/TIFF/BMP via giftopnm/tifftopnm/bmptopnm when those tools exist

 The program prints one line containing the detected image kind ("fits",
 "jpg", "ppm", ...) to stdout.  For compressed inputs it first prints the
 word "compressed", matching the contract expected by augment-xylist.
 */

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <bzlib.h>
#include <zlib.h>

#include "cairoutils.h"
#include "fileutils.h"
#include "pnmio.h"

enum file_type {
    FT_UNKNOWN = 0,
    FT_FITS,
    FT_JPEG,
    FT_PNG,
    FT_PNM,
    FT_GIF,
    FT_TIFF,
    FT_BMP,
    FT_GZIP,
    FT_BZIP2
};

static int verbose = 0;

static int read_magic(const char* fn, unsigned char* buf, size_t n) {
    FILE* f = fopen(fn, "rb");
    size_t got;
    if (!f)
        return -1;
    got = fread(buf, 1, n, f);
    fclose(f);
    return (int)got;
}

static enum file_type detect_type(const char* fn) {
    unsigned char b[16];
    int n = read_magic(fn, b, sizeof(b));
    if (n < 2)
        return FT_UNKNOWN;

    if (b[0] == 0x1f && b[1] == 0x8b)
        return FT_GZIP;
    if (n >= 3 && b[0] == 'B' && b[1] == 'Z' && b[2] == 'h')
        return FT_BZIP2;
    if (n >= 6 && memcmp(b, "SIMPLE", 6) == 0)
        return FT_FITS;
    if (b[0] == 0xff && b[1] == 0xd8)
        return FT_JPEG;
    if (n >= 8 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' && b[3] == 'G' &&
        b[4] == 0x0d && b[7] == 0x0a)
        return FT_PNG;
    if (b[0] == 'P' && b[1] >= '1' && b[1] <= '6')
        return FT_PNM;
    if (n >= 6 && (memcmp(b, "GIF87a", 6) == 0 || memcmp(b, "GIF89a", 6) == 0))
        return FT_GIF;
    if (n >= 4 && ((b[0] == 'I' && b[1] == 'I' && b[2] == 42 && b[3] == 0) ||
                   (b[0] == 'M' && b[1] == 'M' && b[2] == 0 && b[3] == 42)))
        return FT_TIFF;
    if (b[0] == 'B' && b[1] == 'M')
        return FT_BMP;
    return FT_UNKNOWN;
}

static const char* type_name(enum file_type t) {
    switch (t) {
    case FT_FITS: return "fits";
    case FT_JPEG: return "jpg";
    case FT_PNG: return "png";
    case FT_PNM: return "pnm";
    case FT_GIF: return "gif";
    case FT_TIFF: return "tiff";
    case FT_BMP: return "bmp";
    default: return "unknown";
    }
}

static char* make_temp_path(const char* tag) {
    const char* dir = getenv("TMPDIR");
    char* path;
    int fd;
    size_t len;
    if (!dir || !*dir)
        dir = "/tmp";
    len = strlen(dir) + strlen(tag) + 16;
    path = malloc(len);
    if (!path)
        return NULL;
    snprintf(path, len, "%s/%sXXXXXX", dir, tag);
    fd = mkstemp(path);
    if (fd < 0) {
        free(path);
        return NULL;
    }
    close(fd);
    unlink(path);
    return path;
}

static int decompress_gzip(const char* infile, const char* outfile) {
    gzFile gz = gzopen(infile, "rb");
    FILE* fout = NULL;
    unsigned char buf[65536];
    int n;

    if (!gz)
        return -1;
    fout = fopen(outfile, "wb");
    if (!fout) {
        gzclose(gz);
        return -1;
    }
    while ((n = gzread(gz, buf, sizeof(buf))) > 0) {
        if (fwrite(buf, 1, (size_t)n, fout) != (size_t)n) {
            gzclose(gz);
            fclose(fout);
            return -1;
        }
    }
    gzclose(gz);
    if (fclose(fout))
        return -1;
    return n < 0 ? -1 : 0;
}

static int decompress_bzip2(const char* infile, const char* outfile) {
    BZFILE* bz = BZ2_bzopen(infile, "rb");
    FILE* fout = NULL;
    unsigned char buf[65536];
    int n;

    if (!bz)
        return -1;
    fout = fopen(outfile, "wb");
    if (!fout) {
        BZ2_bzclose(bz);
        return -1;
    }
    while ((n = BZ2_bzread(bz, buf, sizeof(buf))) > 0) {
        if (fwrite(buf, 1, (size_t)n, fout) != (size_t)n) {
            BZ2_bzclose(bz);
            fclose(fout);
            return -1;
        }
    }
    BZ2_bzclose(bz);
    if (fclose(fout))
        return -1;
    return 0;
}

static int is_directory(const char* path) {
    struct stat st;
    if (stat(path, &st) != 0)
        return 0;
    return S_ISDIR(st.st_mode);
}

static char* join_path(const char* dir, const char* name) {
    size_t len = strlen(dir) + strlen(name) + 2;
    char* path = malloc(len);
    if (!path)
        return NULL;
    snprintf(path, len, "%s/%s", dir, name);
    return path;
}

static char* find_tool(const char* name, const char* mydir, const char* self) {
    char* p = NULL;
    if (mydir) {
        char* candidate;
        if (is_directory(mydir)) {
            candidate = join_path(mydir, name);
            if (candidate && access(candidate, X_OK) == 0)
                return candidate;
            free(candidate);
        } else {
            p = find_executable(name, mydir);
        }
        if (p)
            return p;
    }
    if (self) {
        p = find_executable(name, self);
        if (p)
            return p;
    }
    return find_executable(name, NULL);
}

static int run_tool(char* const argv[], const char* outfile) {
    pid_t pid;
    int status;

    if (verbose) {
        int i;
        fprintf(stderr, "image2pnm: running:");
        for (i = 0; argv[i]; i++)
            fprintf(stderr, " %s", argv[i]);
        fprintf(stderr, "\n");
    }

    pid = fork();
    if (pid < 0) {
        fprintf(stderr, "image2pnm: fork failed: %s\n", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        int fd = open(outfile, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (fd < 0) {
            fprintf(stderr, "image2pnm: failed to open \"%s\": %s\n",
                    outfile, strerror(errno));
            _exit(127);
        }
        if (dup2(fd, STDOUT_FILENO) < 0)
            _exit(127);
        close(fd);
        execvp(argv[0], argv);
        fprintf(stderr, "image2pnm: failed to run \"%s\": %s\n",
                argv[0], strerror(errno));
        _exit(127);
    }
    if (waitpid(pid, &status, 0) < 0) {
        fprintf(stderr, "image2pnm: waitpid failed: %s\n", strerror(errno));
        return -1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "image2pnm: command failed with status %i\n", status);
        return -1;
    }
    return 0;
}

static int write_sample(FILE* fout, unsigned int value, int bytes) {
    if (bytes == 1) {
        unsigned char c = (unsigned char)value;
        return fwrite(&c, 1, 1, fout) == 1 ? 0 : -1;
    } else {
        unsigned char c[2];
        c[0] = (unsigned char)(value >> 8);
        c[1] = (unsigned char)(value & 0xff);
        return fwrite(c, 2, 1, fout) == 2 ? 0 : -1;
    }
}

/*
 Convert PNM input to binary PNM output.  If force_ppm is set, grayscale
 images are expanded to PPM.  Returns 0 on success.
 */
static int convert_pnm_file(const char* infile, const char* outfile,
                            int force_ppm, char** kind) {
    FILE* fin = fopen(infile, "rb");
    FILE* fout = NULL;
    pnm_header_t hdr;
    int in_depth, out_depth, out_type, bytes;
    size_t npix;
    size_t i;
    int ascii;

    if (!fin) {
        fprintf(stderr, "image2pnm: failed to open \"%s\"\n", infile);
        return -1;
    }
    if (pnm_read_header(fin, &hdr)) {
        fprintf(stderr, "image2pnm: failed to read PNM header from \"%s\"\n", infile);
        fclose(fin);
        return -1;
    }
    if (hdr.type < 2 || hdr.type > 3) {
        if (hdr.type == 5 || hdr.type == 6) {
            /* binary PNM, handled below */
        } else {
            fprintf(stderr, "image2pnm: PBM images are not supported\n");
            fclose(fin);
            return -1;
        }
    }
    if (hdr.maxval > 65535) {
        fprintf(stderr, "image2pnm: unsupported PNM maxval %i\n", hdr.maxval);
        fclose(fin);
        return -1;
    }

    in_depth = pnm_type_depth(hdr.type);
    out_depth = (force_ppm || in_depth == 3) ? 3 : 1;
    out_type = (out_depth == 3) ? 6 : 5;
    bytes = pnm_maxval_bytes(hdr.maxval);
    ascii = !pnm_type_binary(hdr.type);
    npix = (size_t)hdr.width * (size_t)hdr.height;

    fout = fopen(outfile, "wb");
    if (!fout) {
        fprintf(stderr, "image2pnm: failed to open \"%s\"\n", outfile);
        fclose(fin);
        return -1;
    }
    if (pnm_write_header(fout, out_type, hdr.width, hdr.height, hdr.maxval)) {
        fclose(fin);
        fclose(fout);
        return -1;
    }

    if (!ascii) {
        if (in_depth == out_depth) {
            unsigned char buf[8192];
            size_t total = npix * (size_t)in_depth * (size_t)bytes;
            while (total > 0) {
                size_t n = total < sizeof(buf) ? total : sizeof(buf);
                if (fread(buf, 1, n, fin) != n ||
                    fwrite(buf, 1, n, fout) != n) {
                    fprintf(stderr, "image2pnm: failed to copy PNM data\n");
                    fclose(fin);
                    fclose(fout);
                    return -1;
                }
                total -= n;
            }
        } else {
            for (i = 0; i < npix; i++) {
                unsigned int v;
                if (bytes == 1) {
                    int c = fgetc(fin);
                    if (c == EOF) {
                        fprintf(stderr, "image2pnm: unexpected end of PNM data\n");
                        fclose(fin);
                        fclose(fout);
                        return -1;
                    }
                    v = (unsigned char)c;
                } else {
                    int c0 = fgetc(fin);
                    int c1 = fgetc(fin);
                    if (c0 == EOF || c1 == EOF) {
                        fprintf(stderr, "image2pnm: unexpected end of PNM data\n");
                        fclose(fin);
                        fclose(fout);
                        return -1;
                    }
                    v = ((unsigned int)c0 << 8) | (unsigned int)c1;
                }
                if (write_sample(fout, v, bytes) ||
                    write_sample(fout, v, bytes) ||
                    write_sample(fout, v, bytes)) {
                    fprintf(stderr, "image2pnm: failed to write PNM data\n");
                    fclose(fin);
                    fclose(fout);
                    return -1;
                }
            }
        }
    } else {
        for (i = 0; i < npix; i++) {
            unsigned int v[3];
            int j;
            for (j = 0; j < in_depth; j++) {
                int x;
                if (fscanf(fin, "%i", &x) != 1) {
                    fprintf(stderr, "image2pnm: failed to read ASCII PNM data\n");
                    fclose(fin);
                    fclose(fout);
                    return -1;
                }
                v[j] = (unsigned int)x;
            }
            if (in_depth == 1) {
                v[1] = v[0];
                v[2] = v[0];
            }
            for (j = 0; j < out_depth; j++) {
                if (write_sample(fout, v[j], bytes)) {
                    fprintf(stderr, "image2pnm: failed to write PNM data\n");
                    fclose(fin);
                    fclose(fout);
                    return -1;
                }
            }
        }
    }

    fclose(fin);
    if (fclose(fout))
        return -1;
    if (kind)
        *kind = strdup(out_type == 6 ? "ppm" : "pgm");
    return 0;
}

static int write_ppm_rgba(const char* outfile, int W, int H,
                          const unsigned char* rgba) {
    FILE* fout = fopen(outfile, "wb");
    int i;
    int npix = W * H;
    if (!fout) {
        fprintf(stderr, "image2pnm: failed to open \"%s\"\n", outfile);
        return -1;
    }
    if (pnm_write_header(fout, 6, W, H, 255)) {
        fclose(fout);
        return -1;
    }
    for (i = 0; i < npix; i++) {
        unsigned char rgb[3];
        rgb[0] = rgba[4 * i + 0];
        rgb[1] = rgba[4 * i + 1];
        rgb[2] = rgba[4 * i + 2];
        if (fwrite(rgb, 1, 3, fout) != 3) {
            fclose(fout);
            return -1;
        }
    }
    return fclose(fout) ? -1 : 0;
}

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s --infile FILE --outfile FILE [options]\n"
            "  -i, --infile FILE\n"
            "  -o, --outfile FILE\n"
            "  -u, --uncompressed-outfile FILE\n"
            "  -p, --ppm         convert grayscale output to PPM\n"
            "  -e, --extension N FITS extension\n"
            "      --mydir DIR   search directory for an-fitstopnm\n"
            "  -v, --verbose\n",
            prog);
}

int main(int argc, char** argv) {
    const char* infile = NULL;
    const char* outfile = NULL;
    const char* uncompressed = NULL;
    const char* mydir = NULL;
    int force_ppm = 0;
    int extension = -1;
    char* temp_uncompressed = NULL;
    int created_uncompressed = 0;
    char* temp_out = NULL;
    const char* current_in;
    enum file_type type;
    char* outkind = NULL;
    int rtn = 1;

    static struct option longopts[] = {
        {"infile", required_argument, 0, 'i'},
        {"outfile", required_argument, 0, 'o'},
        {"uncompressed-outfile", required_argument, 0, 'u'},
        {"ppm", no_argument, 0, 'p'},
        {"extension", required_argument, 0, 'e'},
        {"mydir", required_argument, 0, 1000},
        {"verbose", no_argument, 0, 'v'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };
    int c;

    while ((c = getopt_long(argc, argv, "i:o:u:pe:vhm:", longopts, NULL)) != -1) {
        switch (c) {
        case 'i': infile = optarg; break;
        case 'o': outfile = optarg; break;
        case 'u': uncompressed = optarg; break;
        case 'p': force_ppm = 1; break;
        case 'e': extension = atoi(optarg); break;
        case 'v': verbose = 1; break;
        case 'h': usage(argv[0]); return 0;
        case 1000: mydir = optarg; break;
        default: usage(argv[0]); return 1;
        }
    }

    if (!infile || !outfile) {
        usage(argv[0]);
        return 1;
    }

    current_in = infile;
    type = detect_type(current_in);
    if (type == FT_UNKNOWN) {
        fprintf(stderr, "image2pnm: failed to recognize \"%s\"\n", infile);
        return 1;
    }

    if (type == FT_GZIP || type == FT_BZIP2) {
        int rc;
        if (uncompressed) {
            temp_uncompressed = strdup(uncompressed);
        } else {
            temp_uncompressed = make_temp_path("image2pnm");
            created_uncompressed = 1;
            if (!temp_uncompressed) {
                fprintf(stderr, "image2pnm: failed to create temporary file\n");
                return 1;
            }
        }
        if (verbose)
            fprintf(stderr, "image2pnm: decompressing \"%s\" to \"%s\"\n",
                    current_in, temp_uncompressed);
        if (type == FT_GZIP)
            rc = decompress_gzip(current_in, temp_uncompressed);
        else
            rc = decompress_bzip2(current_in, temp_uncompressed);
        if (rc) {
            fprintf(stderr, "image2pnm: failed to decompress \"%s\"\n", current_in);
            goto cleanup;
        }
        printf("compressed\n");
        fflush(stdout);
        current_in = temp_uncompressed;
        type = detect_type(current_in);
        if (type == FT_UNKNOWN) {
            fprintf(stderr, "image2pnm: failed to recognize decompressed image\n");
            goto cleanup;
        }
    }

    switch (type) {
    case FT_FITS: {
        char* tool = find_tool("an-fitstopnm", mydir, argv[0]);
        char* args[8];
        int ai = 0;
        char extbuf[32];
        char* pgm_out = NULL;
        if (!tool) {
            fprintf(stderr, "image2pnm: couldn't find an-fitstopnm\n");
            goto cleanup;
        }
        if (force_ppm) {
            pgm_out = make_temp_path("image2pnm");
            if (!pgm_out) {
                free(tool);
                fprintf(stderr, "image2pnm: failed to create temporary file\n");
                goto cleanup;
            }
        }
        args[ai++] = tool;
        if (extension >= 0) {
            snprintf(extbuf, sizeof(extbuf), "%i", extension);
            args[ai++] = "-e";
            args[ai++] = extbuf;
        }
        args[ai++] = "-i";
        args[ai++] = (char*)current_in;
        args[ai] = NULL;
        if (run_tool(args, pgm_out ? pgm_out : outfile)) {
            free(tool);
            free(pgm_out);
            goto cleanup;
        }
        free(tool);
        if (pgm_out) {
            if (convert_pnm_file(pgm_out, outfile, 1, &outkind)) {
                unlink(pgm_out);
                free(pgm_out);
                goto cleanup;
            }
            unlink(pgm_out);
            free(pgm_out);
        }
        /* augment-xylist keys off the "fits" line to use the original FITS
           input for source extraction, even when it also asked for a PPM. */
        free(outkind);
        outkind = strdup("fits");
        break;
    }
    case FT_JPEG: {
        int W = 0, H = 0;
        unsigned char* img = cairoutils_read_jpeg(current_in, &W, &H);
        if (!img) {
            fprintf(stderr, "image2pnm: failed to decode JPEG \"%s\"\n", current_in);
            goto cleanup;
        }
        if (write_ppm_rgba(outfile, W, H, img)) {
            free(img);
            goto cleanup;
        }
        free(img);
        outkind = strdup("jpg");
        break;
    }
    case FT_PNG: {
        int W = 0, H = 0;
        unsigned char* img = cairoutils_read_png(current_in, &W, &H);
        if (!img) {
            fprintf(stderr, "image2pnm: failed to decode PNG \"%s\"\n", current_in);
            goto cleanup;
        }
        if (write_ppm_rgba(outfile, W, H, img)) {
            free(img);
            goto cleanup;
        }
        free(img);
        outkind = strdup("png");
        break;
    }
    case FT_PNM: {
        if (convert_pnm_file(current_in, outfile, force_ppm, &outkind)) {
            goto cleanup;
        }
        break;
    }
    case FT_GIF:
    case FT_TIFF:
    case FT_BMP: {
        const char* toolname = type == FT_GIF ? "giftopnm" :
                               type == FT_TIFF ? "tifftopnm" : "bmptopnm";
        char* tool = find_tool(toolname, mydir, argv[0]);
        char* args[3];
        if (!tool) {
            fprintf(stderr, "image2pnm: couldn't find %s for %s input\n",
                    toolname, type_name(type));
            goto cleanup;
        }
        temp_out = make_temp_path("image2pnm");
        if (!temp_out) {
            free(tool);
            fprintf(stderr, "image2pnm: failed to create temporary file\n");
            goto cleanup;
        }
        args[0] = tool;
        args[1] = (char*)current_in;
        args[2] = NULL;
        if (run_tool(args, temp_out)) {
            free(tool);
            goto cleanup;
        }
        free(tool);
        if (convert_pnm_file(temp_out, outfile, force_ppm, &outkind)) {
            goto cleanup;
        }
        break;
    }
    default:
        fprintf(stderr, "image2pnm: unsupported input type for \"%s\"\n", current_in);
        goto cleanup;
    }

    printf("%s\n", outkind ? outkind : type_name(type));
    rtn = 0;

cleanup:
    if (temp_out)
        unlink(temp_out);
    if (temp_uncompressed) {
        if (created_uncompressed)
            unlink(temp_uncompressed);
        free(temp_uncompressed);
    }
    free(outkind);
    return rtn;
}
