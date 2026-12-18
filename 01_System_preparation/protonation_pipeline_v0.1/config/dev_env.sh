#!/usr/bin/env bash

source /software/amber24/amber24/amber.sh
source /home/santi/venvs/protonation/bin/activate

# Amber installations can leave older binaries earlier in PATH.
# Force this run to use the executables matching AMBERHOME.
export PATH="${VIRTUAL_ENV}/bin:${AMBERHOME}/bin:${PATH}"
hash -r

# Resolve the repository root from this script location so copied/renamed
# checkouts remain portable.
_PROTONATION_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROTONATION_ROOT="$(cd "${_PROTONATION_CONFIG_DIR}/.." && pwd)"
export PROTONATION_AMBER_VERSION="Amber24"

echo
echo "Protonation development environment"
echo "===================================="
echo "Python     : $(command -v python)"
echo "Python ver : $(python --version 2>&1)"
echo "pip        : $(command -v pip)"
echo "AMBERHOME  : ${AMBERHOME}"
echo "tleap      : $(command -v tleap)"
echo "cpptraj    : $(command -v cpptraj)"
echo "pdb4amber  : $(command -v pdb4amber)"
echo
