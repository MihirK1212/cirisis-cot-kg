import os

import torch
import torch.distributed as dist

import constants
import runner_builders
import combination_tracker 
from enums import SplitRunType
from itertools import product
from utils import config_utils, gpu_utils


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def get_dummmy_rank_parameter():
    config = config_utils.load_config()
    if config.get(constants.FIELD_USE_DUMMY_RANK_FOR_PARALLEL_ENABLED_MODEL):
        return {"rank": 0}
    return {}


def run(rank, world_size):
    config = config_utils.load_config()
    if config.get(constants.FIELD_RUN_PARALLEL):
        setup(rank, world_size)
        runners = runner_builders.get_runners(rank=rank)
    else:
        runners = runner_builders.get_runners(**get_dummmy_rank_parameter())

    print("DEVICE:", gpu_utils.get_device())

    for epoch in range(config.get(constants.FIELD_NUM_EPOCHS)):
        train_runner = runners.get(SplitRunType.TRAIN, None)
        if train_runner:
            train_runner.run_epoch(epoch)
        else:
            assert "llm" in config.get(constants.FIELD_MODEL_TO_USE)

        if config[constants.FIELD_RUN_PARALLEL]:
            dist.barrier()

        with torch.no_grad():
            validation_runner = runners.get(SplitRunType.VALIDATION, None)
            if validation_runner:
                validation_runner.run_epoch(epoch)
            else:
                assert "llm" in config.get(constants.FIELD_MODEL_TO_USE)

            test_runner = runners[SplitRunType.TEST]
            test_runner.run_epoch(epoch)

    if config[constants.FIELD_RUN_PARALLEL]:
        cleanup()


if __name__ == "__main__":
    options = {
        # constants.FIELD_CRISIS_COT_KG_DISABLE_RGAT: [True, False],
        # constants.FIELD_CRISIS_COT_KG_DISABLE_RATIONALE_LOSS: [True, False],
        # constants.FIELD_CRISIS_COT_KG_DISABLE_COT: [True, False],
        # constants.FIELD_CRISIS_COT_KG_DISABLE_GMCOT_GRAPH_BIAS: [True, False],
        "dummy_config": [False]
    }

    config = config_utils.load_config()

    # Get keys and value lists
    keys = list(options.keys())
    values = list(options.values())

    # Iterate over all combinations
    for combination in product(*values):
        update_config_dict = dict(zip(keys, combination))
        tracking = combination_tracker.is_tracking_enabled(update_config_dict)

        if tracking:
            completed = combination_tracker.load_completed_combinations()
            if combination_tracker.is_combination_done(update_config_dict, completed):
                print(f"Skipping already-completed combination: {update_config_dict}")
                continue
            else:
                print(f"Combination {update_config_dict} is not completed")

        combination_tracker.update_config_yaml(update_config_dict)

        if config[constants.FIELD_RUN_PARALLEL]:
            world_size = torch.cuda.device_count()
            torch.multiprocessing.spawn(run, args=(world_size,), nprocs=world_size)
        else:
            run(None, None)

        if tracking:
            combination_tracker.save_completed_combination(update_config_dict)
            print(f"Logged completed combination: {update_config_dict}")