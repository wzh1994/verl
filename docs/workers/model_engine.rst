Model Engine
============

.. _vermouth: https://github.com/vermouth1992

Author: `Chi Zhang <https://github.com/vermouth1992>`_

Last updated: 12/21/2026.

Current Support Matrix
----------------------

+----------+-----------+--------------+-------------+--------------------------+
| Backends | Model     | Scalability  | Model       | Pain points              |
|          | Supported |              | Definition  |                          |
|          |           |              |             |                          |
+==========+===========+==============+=============+==========================+
| FSDP     | Day 1     | - Dense is OK| Huggingface | Monkey patch can be      |
| +        | support   |              | + monkey    | easily impacted by       |
| ulysses  | HF model  | - MoE is bad | patch       | transformers version     |
+----------+-----------+--------------+-------------+--------------------------+
| MCore    | Limited   | Best         | GPTModel    | Supporting new models is |
|          |           |              | (One model  | difficult                |
|          |           |              | for all)    |                          |
+----------+-----------+--------------+-------------+--------------------------+

-  We monkey patch attention function to support ulysses
-  We monkey patch VLM models to support FSDP with mixed data with and
   without images

Class Hierarchy
---------------

Note that all the workers and trainers run in **SPMD** mode. SFT/DPO/RM
trainer is directly invoked by ``torchrun``. The Actor/Critic worker can
also be invoked by a RayWorkerGroup and provides APIs to a single
controller.

-  Base Engine level: implement model init, optimizer init, lr scheduler
   init, sharding, checkpoint manager.
-  Full Engine level: subclass base engine and implement
   ``forward_step``.
-  Worker/SPMD trainer level: **engine agnostic**, implement training
   logics using abstract engine APIs

RL trainer utilizes workers to construct HybridFlow program. This is out
of the scope of model engine.

Existing Model Types
--------------------

========== ====================== ======================
Model type Language model         Value model
========== ====================== ======================
Input      text/image/video/audio text/image/video/audio
Output     logits for next token  logits as value
========== ====================== ======================

Currently, we have two model types: language model and value model. We
expect to expand the category to include Qwen-Omni family (output both
text and audio) and VLA models.

Data Format
-----------

Currently, verl adopts left-right padding data format in RL trainer.
This creates massive padding when the discrepancy between response
length is large. We will start to implement no-padding format throughout
the whole system.

.. image:: https://github.com/vermouth1992/verl-data/blob/master/images/data_format.png?raw=true
   :alt: Data Format

Here is the migration plan:
- Implement no-padding format in engine
- Add a transformation layer in Actor/Critic worker.
- Replace Actor/Critic Worker in RL trainer
- Implement no-padding throughput system

Checkpoint System
-----------------

.. image:: https://github.com/vermouth1992/verl-data/blob/master/images/verl-ckpt.png?raw=true
   :alt: Model Engine Checkpoint System

The engine constructs the model using huggingface config, then load
weights from huggingface checkpoint. If the engine directly uses
huggingface model definition, it can use function provided by
``transformers``. Otherwise, each engine has to write their own
checkpoint load logic (e.g.,
`Megatron-Bridge <https://github.com/NVIDIA-NeMo/Megatron-Bridge>`__). During model
training, each engine has to implement save_checkpoint and
load_checkpoint that save/load intermediate sharded checkpoint including
model, optimizer and lr scheduler states. Each engine has to implement a
checkpoint merge script, that merges the intermediate sharded checkpoint
back to huggingface format.

Megatron bridge selection
~~~~~~~~~~~~~~~~~~~~~~~~~

The Megatron engine defaults to NVIDIA Megatron-Bridge
(``bridge_backend=nvidia``). For a single-rank BF16 text policy, you can
use ModelScope ``mcore-bridge`` for model construction and full HF weight I/O.
The reference policy inherits the actor's bridge selection.

Start with an isolated CUDA environment containing compatible PyTorch,
Transformer Engine and attention kernels. From the verl checkout, install
the ModelScope checkout alongside Core and verify the resolved packages.
For example, with ``mcore-bridge`` revision ``90afe3c``:

.. code-block:: bash

   uv pip install . 'megatron-core==0.19.2' /path/to/mcore-bridge
   uv pip check

Core 0.19.2 supports this path without the NVIDIA bridge package. Core
0.22.0 requires a ModelScope revision that declares support for it and
implements its model APIs. Core 0.22.0 bundles ``megatron.bridge``, so
installing standalone ``megatron-bridge`` in that environment would give
two packages ownership of the same Python modules.

Apply these overrides to a single-GPU PPO configuration with a supported
language model such as Qwen3-0.6B:

.. code-block:: text

   model_engine=megatron
   actor_rollout_ref.model.use_fused_kernels=false
   actor_rollout_ref.actor.megatron.bridge_backend=mcore
   actor_rollout_ref.actor.megatron.sequence_parallel=false
   actor_rollout_ref.actor.optim.use_checkpoint_opt_param_scheduler=true

Use full-model DDP with all parallel sizes set to one. LoRA, MTP, routing
replay, QAT and Megatron FSDP require the NVIDIA path. To save distributed
model shards and a separate HF export, set
``actor_rollout_ref.actor.megatron.use_dist_checkpointing=true`` and
include both ``model`` and ``hf_model`` in the checkpoint save contents.

API
---

A tentative model engine API can be found:
https://github.com/verl-project/verl/blob/main/verl/workers/engine/base.py#L24

Extension
---------

Add a new backend
~~~~~~~~~~~~~~~~~

-  Start a new folder under ``verl/workers/engine``. Then, implement
   ``transformer_impl.py``. If you want to implement a non-transformer
   model, please contact us in advance.
-  Add the engine config to the GSM8k SFT trainer script:
   https://github.com/verl-project/verl/blob/main/tests/special_e2e/sft/run_sft_engine.sh
-  Invoke the tests with your backend:
   https://github.com/verl-project/verl/blob/main/tests/special_e2e/sft/test_sft_engine_all.sh.
   This test script will run various backends and various
   configurations, and compare the loss and grad norm of the first step
   to make sure they are close.

Add a new model type
~~~~~~~~~~~~~~~~~~~~

-  This is mainly reserved for models whose the output is not just text
   (e.g., Qwen3-Omni). Please discuss with us before you proceed.
