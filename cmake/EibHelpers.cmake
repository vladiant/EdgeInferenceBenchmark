# Centralised warning flags, sanitizer toggle, and clang-tidy wiring for EIB
# first-party targets. See docs/design/DESIGN.md section 3.5 (D-1..D-6).

include(CheckCXXCompilerFlag)

# Full GNU-family strict warning/hardening flag set (design 3.5, adopted
# verbatim). Sanitizer and frame-pointer flags are intentionally NOT listed
# here; they are applied once via generator expression in eib_apply_warnings.
set(EIB_GNU_STRICT_FLAGS
    -Wall -Wextra -Wpedantic
    -Wold-style-cast -Wcast-qual -Wcast-align=strict
    -Wconversion -Wsign-conversion -Warith-conversion
    -Wshadow -Wnull-dereference -Wmisleading-indentation
    -Wduplicated-cond -Wduplicated-branches -Wlogical-op
    -Wimplicit-fallthrough -Wswitch-enum
    -Wshift-overflow=2 -Wshift-negative-value
    -Wformat=2 -Wformat-security
    -Wstrict-aliasing=3 -fstrict-aliasing
    -Wstack-protector -fstack-protector-strong
    -Wnon-virtual-dtor -Woverloaded-virtual
    -Wsuggest-final-types -Wsuggest-final-methods -Wsuggest-override
    -Wuninitialized -Wmaybe-uninitialized
    -Walloca -Wvla
)

function(eib_apply_warnings target)
    if(MSVC)
        # MSVC bypasses the GNU list entirely (D-2).
        target_compile_options(${target} PRIVATE /W4)
    else()
        # Treat "unknown warning option" as a failed probe on Clang-family so a
        # GCC-only flag is rejected rather than silently accepted (D-2).
        check_cxx_compiler_flag("-Werror=unknown-warning-option"
            EIB_HAS_WERROR_UNKNOWN_WARNING)
        set(_eib_probe_guard "")
        if(EIB_HAS_WERROR_UNKNOWN_WARNING)
            set(_eib_probe_guard "-Werror=unknown-warning-option")
        endif()

        foreach(_flag IN LISTS EIB_GNU_STRICT_FLAGS)
            # Sanitize the flag into a valid, unique cache variable name.
            string(MAKE_C_IDENTIFIER "EIB_HAS${_flag}" _flag_var)
            set(CMAKE_REQUIRED_FLAGS "${_eib_probe_guard}")
            check_cxx_compiler_flag("${_flag}" ${_flag_var})
            unset(CMAKE_REQUIRED_FLAGS)
            if(${_flag_var})
                target_compile_options(${target} PRIVATE ${_flag})
            endif()
        endforeach()
    endif()

    # Sanitizers (non-MSVC only): emitted exactly once via a generator
    # expression so -fsanitize never double-applies. Active in Debug configs or
    # whenever EIB_ENABLE_SANITIZERS force-enables them in any config (D-3).
    if(NOT MSVC)
        target_compile_options(${target} PRIVATE
            $<$<OR:$<CONFIG:Debug>,$<BOOL:${EIB_ENABLE_SANITIZERS}>>:-fsanitize=address,undefined;-fno-omit-frame-pointer>)
        target_link_options(${target} PRIVATE
            $<$<OR:$<CONFIG:Debug>,$<BOOL:${EIB_ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>)
    endif()

    # clang-tidy (opt-in, per-target only; never global). The command is
    # assembled in the top-level CMakeLists.txt and left empty when clang-tidy
    # is unavailable, so guard on a non-empty value (D-5).
    if(EIB_ENABLE_CLANG_TIDY AND EIB_CLANG_TIDY_COMMAND)
        set_target_properties(${target} PROPERTIES
            CXX_CLANG_TIDY "${EIB_CLANG_TIDY_COMMAND}")
    endif()
endfunction()
