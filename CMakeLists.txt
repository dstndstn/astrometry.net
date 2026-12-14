cmake_minimum_required(VERSION 3.5)
# The CMake targets are C-only; don't require a C++ compiler in the
# cross-compilation toolchain.
PROJECT(AstrometryNet C)

include(GNUInstallDirs)

set (AstrometryNet_VERSION_MAJOR 0)
set (AstrometryNet_VERSION_MINOR 95)

# Git is optional: source tarballs used by Buildroot have no .git metadata and
# a minimal host may not have git installed.
find_package(Git QUIET)
set(GIT_DATE "")
if (GIT_EXECUTABLE)
    execute_process(
            COMMAND "${GIT_EXECUTABLE}" log -n 1 --format=%cd
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_VARIABLE GIT_DATE
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE GIT_DATE_RESULT
    )
    if (NOT GIT_DATE_RESULT EQUAL 0)
        set(GIT_DATE "")
    endif()
endif()

if(NOT GIT_DATE)
    message(WARNING "Failed to get the git date. Defaulting to a placeholder.")
    set(GIT_DATE "1970-01-01 00:00:00")
else()
    message(STATUS "Git date: ${GIT_DATE}")
endif()
string(REPLACE "\"" "" GIT_DATE ${GIT_DATE})
add_definitions(-DAN_GIT_DATE=\"${GIT_DATE}\")

set(GIT_VERSION "")
if (GIT_EXECUTABLE)
    execute_process(
            COMMAND "${GIT_EXECUTABLE}" describe
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_VARIABLE GIT_VERSION
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE GIT_VERSION_RESULT
    )
    if (NOT GIT_VERSION_RESULT EQUAL 0)
        set(GIT_VERSION "")
    endif()
endif()

if (NOT GIT_VERSION)
    message(WARNING "Failed to get the git version. Defaulting to a placeholder.")
    set(GIT_VERSION "v0.0")
else()
    message(STATUS "Git version: ${GIT_VERSION}")
endif()
string(REPLACE "\"" "" GIT_VERSION ${GIT_VERSION})
add_definitions(-DAN_GIT_REVISION=\"${GIT_VERSION}\")

add_definitions(-DAN_GIT_URL="https://github.com/dstndstn/astrometry.net")
# Match the feature-test macros used by util/makefile.common.
add_definitions(-D_LARGEFILE_SOURCE -D_FILE_OFFSET_BITS=64 -D_GNU_SOURCE)

# Discover dependencies through CMake's find mechanisms so a cross-compilation
# toolchain (for example Buildroot) can redirect the searches to its sysroot
# with CMAKE_FIND_ROOT_PATH / CMAKE_SYSROOT.
find_path(CFITSIO_INCLUDE_DIR NAMES fitsio.h)
find_library(CFITSIO_LIBRARY NAMES cfitsio)
if (NOT CFITSIO_LIBRARY OR NOT CFITSIO_INCLUDE_DIR)
    message(FATAL_ERROR "cfitsio library/headers not found")
endif()

find_package(GSL REQUIRED)

find_library(BLAS_LIBRARY NAMES openblas)
if (NOT BLAS_LIBRARY)
    message(FATAL_ERROR "openblas library not found")
endif()

find_package(ZLIB REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(BZip2 REQUIRED)

# cairo has no CMake Find module, so locate its header and library directly.
# The cairo headers live in <prefix>/include/cairo (as reported by pkg-config
# --cflags cairo), hence the PATH_SUFFIXES entry.
find_path(CAIRO_INCLUDE_DIR NAMES cairo.h PATH_SUFFIXES cairo)
find_library(CAIRO_LIBRARY NAMES cairo)
if (NOT CAIRO_LIBRARY OR NOT CAIRO_INCLUDE_DIR)
    message(FATAL_ERROR "cairo library/headers not found")
endif()

# netpbm is optional: cairoutils falls back to PNG/JPEG/PPM output without it.
find_path(NETPBM_INCLUDE_DIR NAMES netpbm/ppm.h)
find_library(NETPBM_LIBRARY NAMES netpbm)
if (NETPBM_INCLUDE_DIR AND NETPBM_LIBRARY)
    set(ASTROMETRY_HAVE_NETPBM 1)
    message(STATUS "netpbm found: PPM input support enabled")
else()
    set(ASTROMETRY_HAVE_NETPBM 0)
    set(NETPBM_INCLUDE_DIR "")
    set(NETPBM_LIBRARY "")
    message(STATUS "netpbm not found: PPM input support disabled")
endif()

# Generate the same configuration header as the Makefile build.  The Makefile
# probes netpbm by compiling and running a test program; that cannot run when
# cross-compiling, so use the result of the find checks above instead.  Keeping
# this header generated lets include/astrometry/os-features.h remain unchanged
# from upstream and keeps the Makefile build working on the same source tree.
set(ASTROMETRY_OS_FEATURES_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/include/astrometry")
file(MAKE_DIRECTORY "${ASTROMETRY_OS_FEATURES_INCLUDE_DIR}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/os-features-config.h.in"
    "${ASTROMETRY_OS_FEATURES_INCLUDE_DIR}/os-features-config.h"
    @ONLY
)

add_library(AstrometryNet::Cairo UNKNOWN IMPORTED)
set_target_properties(AstrometryNet::Cairo PROPERTIES
    IMPORTED_LOCATION "${CAIRO_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${CAIRO_INCLUDE_DIR}")

include_directories(
    ${CMAKE_CURRENT_BINARY_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/include/astrometry
    ${CFITSIO_INCLUDE_DIR}
    ${GSL_INCLUDE_DIRS}
    ${BZIP2_INCLUDE_DIR}
    ${CAIRO_INCLUDE_DIR}
    ${NETPBM_INCLUDE_DIR}
    include
    include/astrometry
    util
    catalogs
    solver
    plot
    libkd
    qfits-an
)

add_executable(solve-field solver/solve-field.c
                           solver/augment-xylist.c
                           solver/image2xy-files.c)

set(ENGINE_SRCS solver/engine.c
                solver/solverutils.c
                solver/onefield.c
                solver/solver.c
                solver/quad-utils.c
                solver/solvedfile.c
                solver/tweak2.c
                solver/verify.c
                solver/tweak.c
                solver/new-wcs.c
                solver/fits-guess-scale.c
                solver/cut-table.c
                solver/resort-xylist.c)

set(BUILD_INDEX_SRCS solver/build-index.c
                     solver/uniformize-catalog.c
                     solver/startree.c
                     solver/hpquads.c
                     solver/quad-builder.c
                     solver/quad-utils.c
                     solver/codefile.c
                     solver/codetree.c
                     solver/unpermute-stars.c
                     solver/unpermute-quads.c
                     solver/merge-index.c)

add_library(astrometry STATIC ${ENGINE_SRCS} ${BUILD_INDEX_SRCS})

target_include_directories(astrometry PUBLIC include/astrometry include util)

add_library(catalogs STATIC catalogs/openngc.c
                               catalogs/brightstars.c
                               catalogs/constellations.c
                               catalogs/tycho2-fits.c
                               catalogs/tycho2.c
                               catalogs/usnob-fits.c
                               catalogs/usnob.c
                               catalogs/nomad.c
                               catalogs/nomad-fits.c
                               catalogs/ucac3-fits.c
                               catalogs/ucac3.c
                               catalogs/ucac4-fits.c
                               catalogs/ucac4.c
                               catalogs/ucac5-fits.c
                               catalogs/ucac5.c
                               catalogs/2mass-fits.c
                               catalogs/2mass.c
                               catalogs/hd.c
                               catalogs/constellation-boundaries.c)

target_include_directories(catalogs PUBLIC catalogs include/astrometry include)

# The openngc tables are converted from catalogs/NGC.csv by awk scripts.
# Generate them into the build tree at build time instead of running a shell
# script at configure time into the source tree.  This keeps out-of-source
# builds self-contained, works for cross builds, and avoids stale generated
# files in the source tree.  awk is a host tool (the Makefile build needs it
# as well).
find_program(ASTROMETRY_AWK_EXECUTABLE NAMES awk)
if (NOT ASTROMETRY_AWK_EXECUTABLE)
    message(FATAL_ERROR "awk is required to generate the openngc catalog tables")
endif()

set(OPENNGC_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/catalogs")
set(OPENNGC_GENERATE_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/generate-openngc.cmake")
set(OPENNGC_ENTRIES_CSV "${OPENNGC_GENERATED_DIR}/openngc-entries.csv")
set(OPENNGC_NAMES_CSV "${OPENNGC_GENERATED_DIR}/openngc-names.csv")
set(OPENNGC_ENTRIES_C "${OPENNGC_GENERATED_DIR}/openngc-entries.c")
set(OPENNGC_NAMES_C "${OPENNGC_GENERATED_DIR}/openngc-names.c")

function(astrometry_add_openngc_command output input script)
    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND}
                "-DAWK_EXECUTABLE=${ASTROMETRY_AWK_EXECUTABLE}"
                "-DAWK_SCRIPT=${script}"
                "-DINPUT_FILE=${input}"
                "-DOUTPUT_FILE=${output}"
                -P "${OPENNGC_GENERATE_SCRIPT}"
        DEPENDS "${input}" "${script}"
        VERBATIM
    )
endfunction()

astrometry_add_openngc_command(
    "${OPENNGC_ENTRIES_CSV}"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/NGC.csv"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/openngc-entries-csv.awk")
astrometry_add_openngc_command(
    "${OPENNGC_NAMES_CSV}"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/NGC.csv"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/openngc-names-csv.awk")
astrometry_add_openngc_command(
    "${OPENNGC_ENTRIES_C}"
    "${OPENNGC_ENTRIES_CSV}"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/openngc-entries-c.awk")
astrometry_add_openngc_command(
    "${OPENNGC_NAMES_C}"
    "${OPENNGC_NAMES_CSV}"
    "${CMAKE_CURRENT_SOURCE_DIR}/catalogs/openngc-names-c.awk")

add_custom_target(openngc-tables DEPENDS
    "${OPENNGC_ENTRIES_C}"
    "${OPENNGC_NAMES_C}")
add_dependencies(catalogs openngc-tables)
target_include_directories(catalogs BEFORE PRIVATE "${OPENNGC_GENERATED_DIR}")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/catalogs/openngc.c"
    PROPERTIES OBJECT_DEPENDS "${OPENNGC_ENTRIES_C};${OPENNGC_NAMES_C}")

add_library(anfiles STATIC util/multiindex.c
                              util/index.c
                              util/indexset.c
                              util/codekd.c
                              util/starkd.c
                              util/rdlist.c
                              util/xylist.c
                              util/starxy.c
                              util/qidxfile.c
                              util/quadfile.c
                              util/scamp.c
                              util/scamp-catalog.c
                              util/tabsort.c
                              util/wcs-xy2rd.c
                              util/wcs-rd2xy.c
                              util/matchfile.c
)

target_include_directories(anfiles PUBLIC include include/astrometry)

add_library(anbase STATIC util/starutil.c
                             util/mathutil.c
                             util/bl-sort.c
                             util/bl.c
                             util/bt.c
                             util/healpix-utils.c
                             util/healpix.c
                             util/permutedsort.c
                             util/ioutils.c
                             util/fileutils.c
                             util/md5.c
                             util/an-endian.c
                             util/errors.c
                             util/an-opts.c
                             util/tic.c
                             util/log.c
                             util/datalog.c
                             util/sparsematrix.c
                             util/coadd.c
                             util/convolve-image.c
                             util/resample.c
                             util/intmap.c
                             util/histogram.c
                             util/histogram2d.c)
target_include_directories(anbase PUBLIC include include/astrometry)

set(UTILS_SRC util/sip-utils.c
              util/fit-wcs.c
              util/sip.c
              util/anwcs.c
              util/wcs-resample.c
              util/gslutils.c
              util/wcs-pv2sip.c
              util/matchobj.c
              util/fitsioutils.c
              util/sip_qfits.c
              util/xylist-filter.c
              util/pnmio.c
              util/fitstable.c
              util/fitsbin.c
              util/fitsfile.c
              util/tic.c)

set(SIMPLEXY_SRC util/dallpeaks.c
                  util/dcen3x3.c
                  util/dfind.c
                  util/dmedsmooth.c
                  util/dobjects.c
                  util/dpeaks.c
                  util/dselip.c
                  util/dsigma.c
                  util/dsmooth.c
                  util/image2xy.c
                  util/simplexy.c
                  util/ctmf.c)

add_library(anutils STATIC ${UTILS_SRC} ${SIMPLEXY_SRC})
target_include_directories(anutils PUBLIC include include/astrometry)

# Image output helpers used by plot-constellations.  This was built as a
# standalone object (util/cairoutils.o) by the Makefile build; here it is a
# small static library so its cairo/png/jpeg dependencies are explicit.
add_library(cairoutils STATIC util/cairoutils.c)
target_include_directories(cairoutils PUBLIC
    include
    include/astrometry
    util
)
if (ASTROMETRY_HAVE_NETPBM)
    target_include_directories(cairoutils PRIVATE ${NETPBM_INCLUDE_DIR})
endif()
target_link_libraries(cairoutils PUBLIC
    anutils
    AstrometryNet::Cairo
    PNG::PNG
    JPEG::JPEG
    ZLIB::ZLIB
    ${NETPBM_LIBRARY}
)

add_library(qfits STATIC qfits-an/anqfits.c
                            qfits-an/qfits_card.c
                            qfits-an/qfits_convert.c
                            qfits-an/qfits_error.c
                            qfits-an/qfits_header.c
                            qfits-an/qfits_image.c
                            qfits-an/qfits_md5.c
                            qfits-an/qfits_table.c
                            qfits-an/qfits_time.c
                            qfits-an/qfits_tools.c
                            qfits-an/qfits_byteswap.c
                            qfits-an/qfits_memory.c
                            qfits-an/qfits_rw.c
                            qfits-an/qfits_float.c
                            qfits-an/md5.c)
target_include_directories(qfits PUBLIC include include/astrometry)

set(KD_SRC libkd/kdtree.c
           libkd/kdtree_dim.c
           libkd/kdtree_mem.c)

set(KD_FITS_SRC libkd/kdtree_fits_io.c)

set(KD_INTERNALS_SRC libkd/kdint_ddd.c
                     libkd/kdint_fff.c
                     libkd/kdint_lll.c
                     libkd/kdint_ddu.c
                     libkd/kdint_duu.c
                     libkd/kdint_dds.c
                     libkd/kdint_dss.c)

set(DT_SRC libkd/dualtree.c
           libkd/dualtree_rangesearch.c
           libkd/dualtree_nearestneighbour.c)

add_library(kd STATIC ${KD_SRC} ${KD_FITS_SRC} ${KD_INTERNALS_SRC} ${DT_SRC})
target_include_directories(kd PUBLIC include include/astrometry)

# Ordered internal library list, matching the upstream Makefile link order.
set(ASTROMETRY_CORE_LIBS
    astrometry
    catalogs
    anfiles
    kd
    anutils
    anbase
    qfits
)
set(ASTROMETRY_EXTERNAL_LIBS
    BZip2::BZip2
    ZLIB::ZLIB
    JPEG::JPEG
    PNG::PNG
    ${CFITSIO_LIBRARY}
    ${NETPBM_LIBRARY}
    ${GSL_LIBRARIES}
    ${BLAS_LIBRARY}
    m
)

function(astrometry_add_executable target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE
        ${ASTROMETRY_CORE_LIBS}
        ${ASTROMETRY_EXTERNAL_LIBS})
    set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS ${target})
endfunction()

function(astrometry_add_plot_executable target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE
        cairoutils
        ${ASTROMETRY_CORE_LIBS}
        ${ASTROMETRY_EXTERNAL_LIBS})
    set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS ${target})
endfunction()

# ---------------------------------------------------------------------------
# Utility programs (upstream util/Makefile: PROGS + MAIN_PROGS)
# ---------------------------------------------------------------------------
foreach(tool
        an-fitstopnm an-pnmtofits downsample-fits fits-flip-endian
        hpsplit wcs-to-tan get-healpix fits-column-merge subtable
        fitsgetext wcsinfo pad-file wcs-match removelines uniformize)
    astrometry_add_executable(${tool} util/${tool}.c)
endforeach()

foreach(tool
        wcs-resample tabsort wcs-xy2rd wcs-rd2xy fit-wcs wcs-pv2sip)
    astrometry_add_executable(${tool} util/${tool}-main.c)
endforeach()

# C replacements for the Python image2pnm driver and the netpbm helper tools
# that solve-field/augment-xylist invoke at runtime.
astrometry_add_executable(pnmfile util/pnmfile.c)
astrometry_add_executable(ppmtopgm util/ppmtopgm.c)
astrometry_add_executable(pbmtopgm util/pbmtopgm.c)
astrometry_add_executable(pnmscale util/pnmscale.c)
astrometry_add_plot_executable(jpegtopnm util/jpegtopnm.c)
astrometry_add_plot_executable(pnmtopng util/pnmtopng.c)
astrometry_add_plot_executable(image2pnm util/image2pnm.c)

# ---------------------------------------------------------------------------
# Catalog programs (upstream catalogs/Makefile)
# ---------------------------------------------------------------------------
foreach(tool
        build-hd-tree tycho2tofits usnobtofits nomadtofits
        2masstofits ucac5tofits ucac3tofits ucac4tofits)
    astrometry_add_executable(${tool} catalogs/${tool}.c)
endforeach()

# ---------------------------------------------------------------------------
# libkd helper programs (upstream libkd/Makefile)
# ---------------------------------------------------------------------------
foreach(tool checktree fix-bb demo)
    astrometry_add_executable(${tool} libkd/${tool}.c)
endforeach()

# ---------------------------------------------------------------------------
# Solver programs (upstream solver/Makefile)
# ---------------------------------------------------------------------------
foreach(tool
        wcs-grab get-wcs query-starkd
        certifiable printsolved mergesolved subwcs
        index-to-table setsolved index-info control-program
        tablist modhead tabmerge liststruc listhead imarith imstat
        fitscopy imcopy
        quadidx quadsperstar startree2rdls diffractionFlag_check hpgrid)
    astrometry_add_executable(${tool} solver/${tool}.c)
endforeach()

foreach(tool
        new-wcs fits-guess-scale startree hpquads codetree
        unpermute-quads unpermute-stars merge-index
        uniformize-catalog resort-xylist)
    astrometry_add_executable(${tool} solver/${tool}-main.c)
endforeach()

astrometry_add_executable(image2xy
    solver/image2xy-main.c
    solver/image2xy-files.c)
astrometry_add_executable(augment-xylist
    solver/augment-xylist-main.c
    solver/augment-xylist.c
    solver/image2xy-files.c)
astrometry_add_executable(build-astrometry-index solver/build-index-main.c)
astrometry_add_executable(allquads solver/allquads-main.c solver/allquads.c)

astrometry_add_executable(fitsverify
    solver/ftverify.c
    solver/fvrf_data.c
    solver/fvrf_file.c
    solver/fvrf_head.c
    solver/fvrf_key.c
    solver/fvrf_misc.c)
target_compile_definitions(fitsverify PRIVATE STANDALONE)
target_compile_options(fitsverify PRIVATE -trigraphs)

# Plot support library and plotting programs (upstream plot/Makefile).
set(PLOTSTUFF_SRCS
    plot/plotstuff.c
    plot/plotfill.c
    plot/plotxy.c
    plot/plotimage.c
    plot/plotannotations.c
    plot/plotgrid.c
    plot/plotoutline.c
    plot/plotindex.c
    plot/plotradec.c
    plot/plothealpix.c
    plot/plotmatch.c)
add_library(plotstuff_lib STATIC ${PLOTSTUFF_SRCS})
target_link_libraries(plotstuff_lib PUBLIC
    cairoutils
    ${ASTROMETRY_CORE_LIBS}
    ${ASTROMETRY_EXTERNAL_LIBS})

astrometry_add_plot_executable(plotquad plot/plotquad.c)
add_executable(plotxy plot/plotxy-main.c)
target_link_libraries(plotxy PRIVATE plotstuff_lib)
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS plotxy)
add_executable(plotstuff plot/plotstuff-main.c)
target_link_libraries(plotstuff PRIVATE plotstuff_lib)
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS plotstuff)

# Extra solver programs that also use the plotting helpers.
add_executable(tweak solver/tweak-main.c)
target_link_libraries(tweak PRIVATE plotstuff_lib ${ASTROMETRY_CORE_LIBS} ${ASTROMETRY_EXTERNAL_LIBS})
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS tweak)
add_executable(whynot solver/whynot.c)
target_link_libraries(whynot PRIVATE plotstuff_lib ${ASTROMETRY_CORE_LIBS} ${ASTROMETRY_EXTERNAL_LIBS})
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS whynot)
astrometry_add_plot_executable(demo_dsmooth solver/demo_dsmooth.c)

target_link_libraries(solve-field PRIVATE
    ${ASTROMETRY_CORE_LIBS}
    ${ASTROMETRY_EXTERNAL_LIBS})
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS solve-field)

add_executable(astrometry-engine solver/engine-main.c)
target_link_libraries(astrometry-engine PRIVATE
    ${ASTROMETRY_CORE_LIBS}
    ${ASTROMETRY_EXTERNAL_LIBS})
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS astrometry-engine)
target_include_directories(astrometry-engine PUBLIC include include/astrometry util)

# plot-constellations uses the same C libraries as the Makefile build:
# libcatalogs + libanfiles + libkd + libanutils + libanbase + libqfits, plus
# cairoutils for image output.  No Python/SWIG code is involved.
add_executable(plot-constellations plot/plot-constellations.c)
target_include_directories(plot-constellations PRIVATE
    include
    include/astrometry
    catalogs
    util
    plot
)
target_link_libraries(plot-constellations PRIVATE
    cairoutils
    ${ASTROMETRY_CORE_LIBS}
    ${ASTROMETRY_EXTERNAL_LIBS})
set_property(GLOBAL APPEND PROPERTY ASTROMETRY_BIN_TARGETS plot-constellations)

get_property(ASTROMETRY_BIN_TARGETS GLOBAL PROPERTY ASTROMETRY_BIN_TARGETS)
list(REMOVE_DUPLICATES ASTROMETRY_BIN_TARGETS)
install(TARGETS ${ASTROMETRY_BIN_TARGETS}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
