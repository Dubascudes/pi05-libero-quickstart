# pi05-libero-quickstart

Download the PyTorch π0.5 LIBERO checkpoint from Hugging Face, run it in the LIBERO simulator, and record every input to and output from the model over an episode.

The checkpoint is [`lerobot/pi05_libero_finetuned`](https://huggingface.co/lerobot/pi05_libero_finetuned): the [LeRobot](https://github.com/huggingface/lerobot) PyTorch port of Physical Intelligence's π0.5, fine-tuned on LIBERO. It is loaded with LeRobot's `PI05Policy`.

## Requirements

- Linux (LIBERO does not support other platforms)
- Python 3.12
- An NVIDIA GPU with about 12 GB of free memory (the notebook used 10.6 GB in `nvidia-smi`)
- About 15 GB of disk: 7.5 GB for the checkpoint, the rest for the Python environment

## 1. Install

```bash
conda create -n pi05-libero python=3.12 -y
conda activate pi05-libero
pip install -r requirements.txt
```

This installs `lerobot[pi,libero]==0.7.0`, which brings PyTorch, MuJoCo and the LIBERO simulator (`hf-libero`).

## 2. Hugging Face access

The policy's tokenizer comes from `google/paligemma-3b-pt-224`, which is a gated repository.

1. Accept the license at <https://huggingface.co/google/paligemma-3b-pt-224> while logged in.
2. Log in on your machine with a [read token](https://huggingface.co/settings/tokens):

```bash
hf auth login
```

## 3. Download the checkpoint

```bash
bash download_checkpoint.sh
```

That runs:

```bash
hf download lerobot/pi05_libero_finetuned --local-dir checkpoints/pi05_libero_finetuned
```

and leaves these files in `checkpoints/pi05_libero_finetuned/`:

| File | Content |
|---|---|
| `model.safetensors` (7.5 GB) | PyTorch weights |
| `config.json` | `PI05Config`: input/output features, chunk size, dtype |
| `policy_preprocessor.json` + `.safetensors` | Input pipeline and state normalization statistics |
| `policy_postprocessor.json` + `.safetensors` | Action un-normalization statistics |

Loading it in Python takes three lines:

```python
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.factory import make_pre_post_processors

policy = PI05Policy.from_pretrained("checkpoints/pi05_libero_finetuned").to("cuda").eval()
preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path="checkpoints/pi05_libero_finetuned")
```

You can skip the download and pass the hub id `lerobot/pi05_libero_finetuned` in both places; the files then go to the Hugging Face cache.

## 4. Run the notebook

```bash
jupyter lab pi05_libero_demo.ipynb
```

The notebook is committed with its outputs, so you can read it before running anything. It:

1. loads the policy and its pre/post-processors,
2. creates a LIBERO task (`libero_object`, task 0 by default),
3. runs one episode with the same loop as `lerobot-eval` (`preprocessor → policy.select_action → postprocessor → env.step`),
4. records each model call and each environment step,
5. saves the recording and reads it back,
6. replays a recorded model call and checks the output matches.

The first run downloads the LIBERO scene assets to `~/.cache/libero`.

## How the recording works

The rollout loop is plain LeRobot inference and contains no recording code. The recorder attaches from outside by wrapping two methods of the network, `policy.model`:

- `sample_actions` is the network's single entry point at inference. Its arguments are the model inputs and its return value is the model output.
- `sample_noise` draws the initial flow-matching noise inside `sample_actions`, which is also a model input.

`policy.select_action` runs the network once every 10 environment steps (`n_action_steps`). Each run returns a chunk of 50 actions, of which the first 10 are executed.

## What gets recorded

`recordings/episode.npz` holds two groups of arrays. `C` is the number of model calls and `T` the number of environment steps.

Per model call:

| Key | Shape | Content |
|---|---|---|
| `calls/env_step` | `(C,)` | Environment step at which the call happened |
| `calls/in.images` | `(C, 1, 3, 3, 224, 224)` | The three images given to the network, in `[-1, 1]` (agent view, wrist, blank padding camera) |
| `calls/in.image_masks` | `(C, 1, 3)` | `False` marks the padding camera |
| `calls/in.tokens`, `calls/in.token_mask` | `(C, 1, 200)` | Prompt token ids and attention mask |
| `calls/in.noise` | `(C, 1, 50, 32)` | Initial flow-matching noise |
| `calls/out.actions` | `(C, 1, 50, 32)` | Network output: normalized action chunk, padded to 32 dimensions (the first 7 are the LIBERO action) |

Per environment step:

| Key | Shape | Content |
|---|---|---|
| `steps/obs.image`, `steps/obs.image2` | `(T, 360, 360, 3)` | Raw `uint8` camera frames |
| `steps/obs.state` | `(T, 8)` | End-effector position (3), axis-angle orientation (3), gripper joints (2) |
| `steps/action` | `(T, 7)` | Action sent to the simulator: end-effector delta (6), gripper (1) |
| `steps/reward`, `steps/terminated`, `steps/success` | `(T,)` | Step outcome |

`recordings/episode.json` holds the task, seed and settings. `recordings/episode.mp4` shows both cameras.

In π0.5 the robot state reaches the network through the text prompt, not as a tensor. The preprocessor discretizes the normalized state into 256 bins and writes it into the prompt. Decoding the recorded tokens gives, for example:

```
Task: pick up the alphabet soup and place it in the basket, State: 2 96 -1 190 159 141 234 22;\nAction: 
```

The notebook also shows how to turn a recorded output chunk back into environment actions with the postprocessor.

One episode of about 200 steps is roughly 105 MB compressed.

## Troubleshooting

- **`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`**: a system CUDA install on `LD_LIBRARY_PATH` is shadowing the cuDNN that ships with PyTorch. Start Jupyter with `env -u LD_LIBRARY_PATH jupyter lab`, or register a kernel that clears the variable and select it in the notebook: `python -m ipykernel install --user --name pi05-libero --display-name "Python (pi05-libero)" --env LD_LIBRARY_PATH ""`.
- **Rendering errors on a machine without EGL**: change `MUJOCO_GL` in the first notebook cell from `egl` to `osmesa`.
- **`401` / gated repo error when the tokenizer loads**: redo step 2.
- **An existing `~/.libero/config.yaml`** from another LIBERO install is not used or modified. The notebook writes its own config to `.libero/` in this folder.

## Versions tested

`lerobot 0.7.0`, `torch 2.15.0`, `hf-libero 0.1.5`, `mujoco 3.8.1`, Python 3.12, RTX 4070 Ti SUPER (16 GB). LeRobot's environment API has changed between releases, so keep the pin in `requirements.txt` unless you are ready to update the notebook.

The checkpoint is released under the [Gemma license](https://ai.google.dev/gemma/terms).
