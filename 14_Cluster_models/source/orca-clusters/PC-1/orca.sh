#!/bin/bash
#SBATCH --job-name=PC-1-orca
#SBATCH --partition=cpu
#SBATCH --mem=24GB
#SBATCH --erro=job.%j.err
#SBATCH --output=job.%j.out
#SBATCH --mincpus=8
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1


pwd; hostname ; date

#name of the input file
#input=$1

#create scratch space for the job
#SCRATCH=$TMPDIR/${SLURM_JOBID}
#mkdir -p ${SCRATCH}
#cd ${SCRATCH}
#cp -r ${SLURM_SUBMIT_DIR}/* ${SCRATCH}

#load module environment


export LD_LIBRARY_PATH=/software/openmpi/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export LD_LIBRARY_PATH=/software/orca_6_1_0/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PATH=/software/openmpi/bin${PATH:+:${PATH}}
export PATH=/software/orca_6_1_0/${PATH:+:${PATH}}

#run the executable
/software/orca_6_1_0/orca PC-1-orca.inp > PC-1-orca.out


#copy back
#cp -r ${SCRATCH}/* ${SLURM_SUBMIT_DIR}

#remove the scratch directory after the job is done
#rm -rf ${SCRATCH}


