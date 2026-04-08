#!/usr/bin/env bash
set -euo pipefail
# requirement: activated virtual environment with ift installed

# number of cores for macOS/Linux
__nproc() {
    if [ "$(uname)" = "Darwin" ]; then
        sysctl -n hw.logicalcpu
    else
        nproc
    fi
}

# add environment variables for CUDA
PYTHON_SITE=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
LD_LIBRARY_PATH="$(find "$PYTHON_SITE" -type d -path "*/nvidia/*/lib" | tr '\n' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHON_SITE
export LD_LIBRARY_PATH

# download and prepare raw data if the training data is not available
if [ ! -f "data/training/pparg/train.txt" ]; then
    echo "Downloading and preparing pretraining data..."
    ift download chembl_db
    ift prepare chembl
    ift prepare pparg
else
    echo "Pretraining data already exists. Remove data/training/pparg/train.txt to re-run."
fi

# download and prepare sar data
if [ ! -f "sar/prepared.csv" ]; then
    echo "Downloading and preparing fine-tuning data..."
    # download bindingdb not with pydl as it is not very reliable, try out different connections/vpns
    curl -L https://www.bindingdb.org/rwd/bind/BDB-mySQL_All_202508_dmp.zip -o downloads/BDB-mySQL_All_202508_dmp.zip
    unzip -p downloads/BDB-mySQL_All_202508_dmp.zip BDB-mySQL_All_202508.dmp > downloads/BDB-mySQL_All_202508.dmp.d817889fd71c389c1891e75953b045d6a90a802d5858c03ab03d645c156307d7
    ift download binding_db
    ift sar sar_example.toml "Peroxisome%gamma" --bindingdb-like "Peroxisome%gamma"
    cp sar/merged.csv sar/prepared.csv
else
    echo "Fine-tuning data already exists. Remove sar/prepared.csv to re-run."
fi

# pretrain the base model
if [ ! -f "pparg_2l_rnd.h5" ]; then
    echo "Pretraining the base model..."
    ift pretrain train -- pparg 2 -1
    ift pretrain eval -- pparg 2 -1
    echo "View pretraining/2l/x-1/pparg/scores/plot.png and choose the best model"
    read -r -p "Enter the epoch number: " epoch
    padded_epoch=$(printf "%03d" "$epoch")
    cp "pretraining/2l/x-1/pparg/models/${padded_epoch}.h5" "pparg_2l_rnd.h5"
else
    echo "Base model already exists. Remove pparg_2l_rnd.h5 to re-run."
fi

echo "Creating setups..."

# create an array of identifiers to iterate over
names=("PMID: 18771917" "PMID: 17274610" "PMID: 14695833")

i=0
for name in "${names[@]}"; do
    if [ ! -f "runs/run${i}_all/config.json" ]; then
        echo "Setting up run${i}_all..."
        ift setup -- run${i}_all sar/prepared.csv "$name" -1 values 1 2 # for randomized, all, layers=2
    else
        echo "run${i}_all already exists."
    fi
    if [ ! -f "runs/run${i}_v4/config.json" ]; then
        echo "Setting up run${i}_v4..."
        ift setup -- run${i}_v4 sar/prepared.csv "$name" -1 values 4 2 # for randomized, v4, layers=2
    else
        echo "run${i}_v4 already exists."
    fi
    (( ++i )) # preincrement as it would exit with error code when i==0
done

echo "Running fine-tunings..."
for ((i=0; i<${#names[@]}; i++)); do
    echo "Running fine-tuning for run${i}_all..."
    ift run all "run${i}_all" pparg_2l_rnd.h5 --naive-perp-threshold 1.012
    echo "Running fine-tuning for run${i}_v4..."
    ift run all "run${i}_v4" pparg_2l_rnd.h5 --naive-perp-threshold 1.012
done

echo "Scoring runs..."
ift score "run*_all" "run*_v4" --mode adjusted --top-n 30

echo "Prospective run..."

# prospective
echo "Downloading existing ChEMBL and SureChEMBL compounds, takes around 30 minutes..."
ift download chembl_compounds surechembl_compounds --n-jobs "$(__nproc)"
echo "Compounds downloaded."

if [ ! -f "runs/prospective/config.json" ]; then
    # using PMID: 17274610 as example, not the same as config.json
    echo "Setting up prospective run..."
    ift setup -- prospective sar/prepared.csv "PMID: 17274610" -1 values 5 2 --holdout-frac 0.0
else
    echo "Prospective run already exists."
fi

if [ ! -f "runs/prospective_all/config.json" ]; then
    # using PMID: 17274610 as example, not the same as config.json
    echo "Setting up prospective run (all)..."
    ift setup -- prospective sar/prepared.csv "PMID: 17274610" -1 values 1 2 --holdout-frac 0.0
else
    echo "Prospective run (all) already exists."
fi

if [ ! -f "finals/prospective/top_all.smi" ]; then
    echo "Sampling on prospective (all)..."
    read -r -p "Clear existing models? (y/N): " reply
    if [ "$reply" = "y" ]; then
        rm -rf finals/prospective/runs
    fi
    ift final -- prospective_all pparg_2l_rnd.h5 1.012 top_all.smi
else
    echo "Top compounds for prospective (all) already exists. Remove finals/prospective/top_all.smi to re-run."
fi

echo "Sampling on prospective..."
read -r -p "Clear existing models? (y/N): " reply
if [ "$reply" = "y" ]; then
    rm -rf finals/prospective/runs
fi
ift final --filter-smis finals/prospective/top_all.smi -- prospective pparg_2l_rnd.h5 1.012 top_final.smi
