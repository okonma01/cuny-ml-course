# Network features for suspicious account detection

Can a model find more flagged accounts if it knows who sends money to whom? I tested this question with three synthetic payment networks from IBM AMLSim. I compared 16 transaction features with a set that adds 12 network features.

At a 5% review budget, the network features increased recall in all nine comparisons. Recall is the share of flagged accounts found. The test uses accounts from networks that the models can already observe.

See the [test results](results/benchmark_results.csv) and the [validation results for each feature group](results/ablation_results.csv).

## Run the study

I used an M1 MacBook with Git, Python 3.12, and `uv`. 

To begin, open a terminal in the repository root.

### Install the software

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests

git clone https://github.com/IBM/AMLSim.git vendor/AMLSim
git -C vendor/AMLSim checkout 7338a4bcb1af9bcfea2201ad7daccfe2a4d569ca
.venv/bin/python scripts/setup_amlsim.py
```

### Generate the three datasets

Use seeds 101, 202, and 303. Each simulation runs for 10,000 steps and writes its files to `data/`.

```sh
mkdir -p data/raw
java=$(find "$PWD/.tools/java" -path '*/Contents/Home/bin/java' -print | head -n 1)
(
  set -e
  cd vendor/AMLSim
  config=../../configs/amlsim.json
  for seed in 101 202 303; do
    run="seed_${seed}_10000"
    RANDOM_SEED=$seed ../../.sim-venv/bin/python scripts/transaction_graph_generator.py "$config" "$run"
    RANDOM_SEED=$seed "$java" -Xmx2g "-Dsimulation_name=$run" -cp 'jars/*:target/classes' amlsim.AMLSim "$config"
  done
)
```

### Check the results

Run these commands in order. The first command checks the simulation files and writes the account splits.

```sh
.venv/bin/python study.py --correlations
.venv/bin/python ablation.py
.venv/bin/python benchmark.py
```

Find the new CSV files in `output/`. Compare the 45 validation rows and 18 test rows with the tables in `results/`. Run times can differ.
