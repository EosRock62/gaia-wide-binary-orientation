# Common settings of the reproduction scripts (included with "source").
# The analysis scripts in code/ read and write below the directory given by the environment variable WBO_ROOT
# (sub-directories out/ and data/); the scripts here set it to the chosen working directory.

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1      # do not create __pycache__ directories in the package
CODE="$PKG/code"
MAM="$PKG/data/EEM_dwarf_UBVIJHK_colors_Teff_2022.04.16.txt"

workdir() {                 # $1 = working directory
    W="$(mkdir -p "$1" && cd "$1" && pwd)"
    mkdir -p "$W/out" "$W/data"
    export WBO_ROOT="$W"
    export NUMBA_CACHE_DIR="$W/numba_cache"   # compiled functions are cached in the working directory, not in the package
    O="$W/out"; D="$W/data"
    echo "working directory: $W"
}

step() { echo; echo "===== $* ====="; }
