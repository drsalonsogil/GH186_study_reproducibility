#!/bin/bash
#SBATCH --job-name=mep-001-orca
#SBATCH --partition=cpu
#SBATCH --mem=24GB
#SBATCH --error=mep-001.%j.err
#SBATCH --output=mep-001.%j.out
#SBATCH --mincpus=8
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --nodelist=tryptophane

pwd; hostname ; date

export LD_LIBRARY_PATH=/software/openmpi/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export LD_LIBRARY_PATH=/software/orca_6_1_0/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PATH=/software/openmpi/bin${PATH:+:${PATH}}
export PATH=/software/orca_6_1_0/${PATH:+:${PATH}}

/software/orca_6_1_0/orca mep-001.inp > mep-001.out
