# Generate one openngc table with awk.
#
# This script is run by add_custom_command() at build time.  It is invoked with:
#   AWK_EXECUTABLE : path to awk
#   AWK_SCRIPT     : awk program
#   INPUT_FILE     : input file
#   OUTPUT_FILE    : output file

if(NOT AWK_EXECUTABLE OR NOT AWK_SCRIPT OR NOT INPUT_FILE OR NOT OUTPUT_FILE)
    message(FATAL_ERROR
        "generate-openngc.cmake requires AWK_EXECUTABLE, AWK_SCRIPT, INPUT_FILE and OUTPUT_FILE")
endif()

get_filename_component(_output_dir "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${_output_dir}")

# Make awk's numeric output deterministic regardless of the host locale.
set(ENV{LC_ALL} "C")

execute_process(
    COMMAND "${AWK_EXECUTABLE}" "-F;" "-f" "${AWK_SCRIPT}" "${INPUT_FILE}"
    OUTPUT_FILE "${OUTPUT_FILE}"
    ERROR_VARIABLE _awk_error
    RESULT_VARIABLE _awk_result
)
if(NOT _awk_result EQUAL 0)
    file(REMOVE "${OUTPUT_FILE}")
    message(FATAL_ERROR "awk failed with result ${_awk_result}: ${_awk_error}")
endif()
