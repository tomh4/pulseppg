### Pulse-PPG — How the Project Works

This document explains the overall architecture and execution flow of the Pulse‑PPG codebase: how experiments are configured and launched, how data is loaded, how models are trained and evaluated, and how to extend the project for your own use cases.

#### High‑level overview

- The entry point `run_exp.py` orchestrates everything: it selects an experiment configuration, prepares the runtime, loads datasets, builds the model, trains it (optionally), and then runs a sequence of evaluation tasks.
- Experiments are defined declaratively using class‑based configs in `pulseppg/experiments/configs/`. A single top‑level config (e.g., `pulseppg`) can specify:
  - Which model class to use and its hyperparameters
  - The backbone network and its parameters
  - The pretraining dataset description
  - A list of evaluation configs (each one is a small supervised task such as linear probes for HR or activity)
- Data loading is handled by typed data configs (SSL vs supervised) combined with dataset utilities that map those configs into PyTorch dataloaders.
- Training logic is encapsulated in model classes under `pulseppg/models/`. For Pulse‑PPG, the main pretraining procedure is the relative contrastive (RelCon) learner.
- Evaluation logic (e.g., linear probes) lives under `pulseppg/eval/`, and reuses a common base that integrates with the pretrained backbone.

#### Directory structure (functional)

- `run_exp.py`: Main script; selects a config, loads data, constructs models, trains and evaluates.
- `pulseppg/experiments/configs/`: Configuration classes that fully specify experiments and their evaluation suite.
- `pulseppg/models/`: Training pipelines.
  - `RelCon/RelCon_Model.py`: Pulse‑PPG’s relative contrastive pretraining.
  - `MotifDist/`: Additional/self‑supervised training approaches (used by some configs).
- `pulseppg/nets/`: Backbone networks. The default is a 1D ResNet (`ResNet1D_Net.py`), parameterized via config (channels, filters, stride, blocks, pooling, etc.).
- `pulseppg/data/`: Dataset base classes, dataset utilities, and dataset processing scripts for public corpora (PPG‑DaLiA, WESAD, SDB, PPG‑BP, etc.).
- `pulseppg/eval/`: Evaluation pipelines (classification and regression), typically linear probes attached to frozen pretrained features.
- `pulseppg/utils/`: Utilities for logging, environment initialization, device/threads, dynamic imports, etc.

#### Execution flow (run_exp.py)

1. Parse CLI arguments:
   - `--config` (`-c`): Which experiment to run (key in the global configs map)
   - `--retrain`: Force retraining the pretraining model
   - `--retrain_eval`: Force retraining evaluation heads (e.g., linear probes)
   - `--resume_on`: Resume unfinished pretraining
2. Fetch the experiment config from the registry by key and set a run directory.
3. Initialize the runtime via `init_dl_program(...)` (device, threads, seeds, etc.).
4. Load pretraining data using the config’s `data_config`.
5. Dynamically instantiate the model via `utils.imports.import_model(...)`, using the config’s `model_folder`/`model_file` and `net_config`.
6. If needed, train the model (`model.fit()`), then prepare to evaluate.
7. For each `eval_config` attached to the experiment:
   - Load the evaluation dataset
   - Instantiate the evaluation model (e.g., linear probe)
   - Reload the pretrained backbone (according to `pretrain_epoch`, typically `best`)
   - Call `evalmodel.setup_eval(trained_net=model.net)` to attach the frozen backbone to the eval head
   - Train the eval head if needed, then `evalmodel.test()` to collect metrics
8. Aggregate and save results into a simple CSV for easy spreadsheet pasting.

#### Configuration system

- Configs are simple Python objects with typed fields. The central container for Pulse‑PPG is `RelCon_ModelConfig` (see `pulseppg/models/RelCon/RelCon_Model.py`).
- Example: `pulseppg/experiments/configs/PulsePPG_expconfigs.py` defines `allpulseppg_expconfigs["pulseppg"]`:
  - `data_config`: an `SSLDataConfig` describing where pretraining data lives and how it is normalized/clipped.
  - `net_config`: a `Base_NetConfig` selecting `ResNet1D` and its parameters (in/out channels, base filters, kernel size, stride, depth, and the temporal pooling strategy via `finalpool`).
  - Training hyperparameters: epochs, learning rate, batch size, checkpoint frequency.
  - `eval_configs`: a list of `Base_EvalConfig` instances (one per downstream task), each pointing to a specific evaluation model (`model_folder`/`model_file`) and a supervised `data_config` describing input/target arrays.

These config classes flow through to dynamic import utilities, so the same code paths can flexibly construct different training and evaluation pipelines.

#### Data layer

- Two primary data config types are used:
  - `SSLDataConfig`: For self‑supervised pretraining (unsupervised signals from folders/NPY files, normalization metadata, clipping settings, etc.).
  - `SupervisedDataConfig`: For downstream tasks with labels, referencing preprocessed arrays (e.g., `_ppg_50Hz` for inputs and `_hr`, `_act`, or `_stress_50Hz` for labels).
- Preprocessing scripts under `pulseppg/data/process/` build standardized numpy arrays for each dataset (e.g., PPG‑DaLiA, WESAD, SleepDB, PPG‑BP). You can run them directly to populate `pulseppg/data/datasets/...` for evaluation.
- The utility `pulseppg/utils/datasets.py` and dataset base classes translate these configs into PyTorch `Dataset`/`DataLoader` objects used by the training/evaluation loops.

#### Backbone network

- The default backbone is a 1D ResNet (`pulseppg/nets/ResNet1D/ResNet1D_Net.py`).
- Parameters (set via `net_config`) control channel counts, kernel sizes/strides, depth (`n_block`), and the temporal pooling (`finalpool`) that collapses the time dimension. This temporal pooling lets the model accept variable‑length inputs at pretraining time (e.g., 30s vs 4min segments) while keeping a fixed‑size embedding.

#### Training: RelCon (relative contrastive learning)

- Implemented in `pulseppg/models/RelCon/RelCon_Model.py`.
- Key ideas:
  - Batches include an anchor and a set of within‑user candidate segments.
  - The model embeds each segment via the backbone and computes a relative contrastive loss (`relative_contrastive_loss`), which encourages anchors to be closer to correct within‑user positives relative to other candidates, controlled by a temperature `tau`.
  - A specialized dataset wrapper (`RelCon_ValidCandFolders_Dataset`) constructs the candidate pools on the fly from folder/NPY hierarchies.
- The training loop is standardized by `Base_ModelClass.fit()`, while `Model.run_one_epoch(...)` in RelCon implements the forward pass + loss + optimizer step specific to the relative contrastive objective.

#### Evaluation: linear probes

- Evaluation configs in `PulsePPG_expconfigs.py` include tasks like:
  - PPG‑DaLiA heart rate regression
  - PPG‑DaLiA activity classification
  - WESAD stress detection (binary and multiclass)
  - SleepDB sleep stage classification
  - PPG‑BP systolic/diastolic BP regression and average HR
- For each task, `Base_EvalClass` (in `pulseppg/eval/Base_Eval.py`) manages the lifecycle. The pretrained backbone is loaded and frozen, and a lightweight head (e.g., linear regressor or classifier) is trained.
- Outputs from `evalmodel.test()` are aggregated into the summary CSV by `run_exp.py`.

#### Common utilities and patterns

- `pulseppg/utils/utils.py` provides utilities such as logging (`printlog`), environment setup (`init_dl_program`), and parameter counting. Logging is written into the run directory under `pulseppg/experiments/out/<run_dir>`.
- `pulseppg/utils/imports.py` dynamically imports the specified `model_folder/model_file` based on the config, so adding a new model or eval head is as simple as creating the module and pointing the config to it.
- Checkpointing: Each model/eval class constructs a `state_dict` including the network(s), optimizer state, and bookkeeping like `epoch` and `test_loss`. Best checkpoints are saved as `checkpoint_best.pkl` under the run directory.

#### How to run

- Evaluate the released pretrained Pulse‑PPG model:
  - Download weights with the provided script (see `README.md`).
  - Run: `python run_exp.py --config pulseppg --retrain_eval`
    - This will (re)train only the evaluation heads if no best checkpoint exists, and then test each task.

- Retrain from scratch on your own pretraining data:
  - Adjust `data_folder` paths in `experiments/configs/MotifDist_expconfigs.py` and/or `PulsePPG_expconfigs.py` to point to your pretraining data hierarchy (see `pulseppg/data/process/DUMMY.py` for expected layout).
  - Run:
    - `python run_exp.py --config motifdist --retrain` (if using that stage)
    - `python run_exp.py --config pulseppg --retrain`

- Evaluate on your own downstream dataset:
  - Place processed arrays under `pulseppg/data/datasets/<your_dataset>/` with names matching your `SupervisedDataConfig` (e.g., `_ppg_50Hz` for inputs and your chosen label suffix).
  - Add a new `Base_EvalConfig` entry in `PulsePPG_expconfigs.py` (or your custom config file) and run `python run_exp.py --config pulseppg`.

#### Extending the project

- New backbone: Implement a class under `pulseppg/nets/<YourNet>/` and expose a constructor; point a `Base_NetConfig` to it.
- New pretraining objective: Create a new model under `pulseppg/models/<YourMethod>/` inheriting from `Base_ModelClass`; implement `run_one_epoch(...)` and, if needed, a custom dataloader setup similar to RelCon.
- New downstream task: Add an eval module under `pulseppg/eval/<TaskType>/` (or reuse linear probes), define a `Base_EvalConfig`, and add it to your experiment’s `eval_configs`.

#### Gotchas and tips

- Be consistent with data array names and suffixes referenced by `X_annotates` and `y_annotate` in `SupervisedDataConfig`.
- If you change segment lengths or sampling rates, ensure the backbone’s temporal pooling (`finalpool`) and dataloaders still yield compatible shapes.
- Use `--retrain` or `--retrain_eval` to overwrite existing checkpoints when you’ve changed code or data.

#### Where results live

- All run artifacts (logs, TensorBoard, checkpoints, result CSV) are organized under `pulseppg/experiments/out/<run_dir>/`. For evaluation configs, nested subdirectories are created combining the parent experiment name and the eval config name.
